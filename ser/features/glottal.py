import librosa
import numpy as np
from scipy.signal import butter, filtfilt, lfilter

from ser.config import SR

F0_HOP = 320
_FRAME = 512
_FRAME_HOP = 256
_LEAK = 0.99


def _lpc(x: np.ndarray, order: int) -> np.ndarray:
    x = x * np.hanning(len(x))
    if not np.any(x):
        return np.r_[1.0, np.zeros(order)]
    try:
        a = librosa.lpc(x.astype(np.float64), order=order)
    except (FloatingPointError, np.linalg.LinAlgError):
        return np.r_[1.0, np.zeros(order)]
    return a if np.all(np.isfinite(a)) else np.r_[1.0, np.zeros(order)]


def _integrate(x: np.ndarray) -> np.ndarray:
    return lfilter([1.0], [1.0, -_LEAK], x)


def _iaif_frame(x: np.ndarray, p_vt: int, p_gl: int = 4) -> np.ndarray:
    # Every lfilter/_integrate call starts from zero state, which rings for
    # roughly p_vt+1 samples at the start of each frame (COVAREP iaif.m's
    # fix): prepend a linear ramp so the transient decays inside the ramp,
    # run every filtering step on the ramp-extended signal, and strip the
    # ramp back off before estimating LPC coefficients or returning the flow.
    ramp_len = p_vt + 1
    x_ramp = np.linspace(-x[0], x[0], ramp_len)
    xe = np.concatenate([x_ramp, x])

    g1 = _lpc(x, 1)                                   # coarse glottal tilt
    s1 = lfilter(g1, [1.0], xe)
    vt1 = _lpc(s1[ramp_len:], p_vt)                   # first vocal-tract estimate
    flow1 = _integrate(lfilter(vt1, [1.0], xe))
    g2 = _lpc(flow1[ramp_len:], p_gl)                 # refined glottal model
    vt2 = _lpc(_integrate(lfilter(g2, [1.0], xe))[ramp_len:], p_vt)
    flow2 = _integrate(lfilter(vt2, [1.0], xe))
    return flow2[ramp_len:]


def glottal_flow(y: np.ndarray, sr: int = SR) -> np.ndarray:
    if sr != SR:
        raise ValueError(f"expected {SR} Hz audio, got {sr}")
    if not np.any(y):
        return np.zeros_like(y, dtype=np.float32)
    b, a = butter(4, 70 / (sr / 2), btype="high")
    x = filtfilt(b, a, y.astype(np.float64))
    p_vt = sr // 1000 + 2
    out = np.zeros(len(x) + _FRAME)
    norm = np.zeros(len(x) + _FRAME)
    win = np.hanning(_FRAME)
    padded = np.pad(x, (0, _FRAME))
    for start in range(0, len(x), _FRAME_HOP):
        frame = padded[start:start + _FRAME]
        est = _iaif_frame(frame, p_vt)
        est = est - est.mean()
        out[start:start + _FRAME] += est * win
        norm[start:start + _FRAME] += win
    g = out[:len(x)] / np.maximum(norm[:len(x)], 1e-3)
    b, a = butter(2, 40 / (sr / 2), btype="high")     # remove integration drift
    g = filtfilt(b, a, g)
    peak = np.max(np.abs(g))
    return (g / peak if peak > 0 else g).astype(np.float32)


def f0_contour(y: np.ndarray, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    if sr != SR:
        raise ValueError(f"expected {SR} Hz audio, got {sr}")
    f0, voiced, _ = librosa.pyin(
        y, fmin=65, fmax=500, sr=sr, frame_length=1024, hop_length=F0_HOP
    )
    return f0.astype(np.float32), voiced.astype(bool)
