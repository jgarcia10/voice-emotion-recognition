import librosa
import numpy as np

from ser.config import HOP, N_FFT, SR
from ser.features.glottal import F0_HOP, f0_contour, glottal_flow

_MFCC = [f"mfcc{i}_{s}" for s in ("mean", "std") for i in range(13)]
_DMFCC = [f"dmfcc{i}_{s}" for s in ("mean", "std") for i in range(13)]
FEATURE_NAMES = _MFCC + _DMFCC + [
    "f0_mean", "f0_std", "f0_min", "f0_max", "f0_range",
    "jitter", "shimmer", "hnr",
    "rms_mean", "rms_std",
    "centroid_mean", "centroid_std", "rolloff_mean", "rolloff_std",
    "flux_mean", "flux_std",
    "zcr_mean", "zcr_std",
    "naq", "h1h2",
    "voiced_ratio",
]


def _mean_std(x):
    return [float(np.mean(x)), float(np.std(x))]


def _perturbation(values):
    """Mean absolute consecutive difference relative to the mean (jitter/shimmer)."""
    if len(values) < 3 or np.mean(values) == 0:
        return 0.0
    return float(np.mean(np.abs(np.diff(values))) / np.mean(values))


def _hnr(y, f0, voiced):
    vals = []
    for i in np.flatnonzero(voiced):
        lag = int(round(SR / f0[i]))
        seg = y[i * F0_HOP:i * F0_HOP + 1024]
        if len(seg) < lag + 256:
            continue
        seg = seg - seg.mean()
        r = np.dot(seg[:-lag], seg[lag:]) / (np.dot(seg, seg) + 1e-12)
        r = float(np.clip(r, 1e-3, 1 - 1e-3))
        vals.append(10 * np.log10(r / (1 - r)))
    return float(np.mean(vals)) if vals else 0.0


def _glottal_descriptors(flow, f0_med):
    if not np.isfinite(f0_med) or f0_med <= 0 or not np.any(flow):
        return [0.0, 0.0]
    t0 = SR / f0_med
    d_min = float(np.min(np.diff(flow)))
    naq = float(np.ptp(flow) / (abs(d_min) * t0)) if d_min < 0 else 0.0
    spec = np.abs(np.fft.rfft(flow * np.hanning(len(flow))))
    freqs = np.fft.rfftfreq(len(flow), 1 / SR)

    def harmonic(k):
        band = (freqs > (k - 0.2) * f0_med) & (freqs < (k + 0.2) * f0_med)
        return 20 * np.log10(spec[band].max() + 1e-9) if band.any() else 0.0

    return [naq, float(harmonic(1) - harmonic(2))]


def feature_vector(y, f0=None, voiced=None, flow=None) -> np.ndarray:
    if f0 is None or voiced is None:
        f0, voiced = f0_contour(y)
    if flow is None:
        flow = glottal_flow(y)

    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, n_fft=N_FFT, hop_length=HOP)
    dmfcc = librosa.feature.delta(mfcc)
    out = list(mfcc.mean(1)) + list(mfcc.std(1)) + list(dmfcc.mean(1)) + list(dmfcc.std(1))

    f0v = f0[voiced]
    if len(f0v):
        out += [f0v.mean(), f0v.std(), f0v.min(), f0v.max(), np.ptp(f0v)]
    else:
        out += [0.0] * 5

    rms_f0 = librosa.feature.rms(y=y, frame_length=1024, hop_length=F0_HOP)[0][:len(f0)]
    out += [
        _perturbation(1.0 / f0v) if len(f0v) else 0.0,
        _perturbation(rms_f0[voiced[:len(rms_f0)]]),
        _hnr(y, f0, voiced),
    ]

    stft = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    out += _mean_std(librosa.feature.rms(S=stft, frame_length=N_FFT)[0])
    out += _mean_std(librosa.feature.spectral_centroid(S=stft, sr=SR)[0])
    out += _mean_std(librosa.feature.spectral_rolloff(S=stft, sr=SR)[0])
    out += _mean_std(np.sqrt((np.diff(stft, axis=1) ** 2).sum(0)))
    out += _mean_std(librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0])

    out += _glottal_descriptors(flow, float(np.median(f0v)) if len(f0v) else float("nan"))
    out.append(float(np.mean(voiced)))

    vec = np.asarray(out, dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
