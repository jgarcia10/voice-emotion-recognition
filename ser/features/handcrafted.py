import librosa
import numpy as np
from scipy.signal import find_peaks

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


def _hnr(y, f0, voiced):
    """Harmonics-to-noise ratio per voiced frame, from a window centred on
    the frame (pyin, center=True, centres frame i at sample i*F0_HOP)."""
    vals = []
    for i in np.flatnonzero(voiced):
        lag = int(round(SR / f0[i]))
        c = i * F0_HOP
        seg = y[max(0, c - 512):c + 512]
        if len(seg) < lag + 256:
            continue
        seg = seg - seg.mean()
        r = np.dot(seg[:-lag], seg[lag:]) / (np.dot(seg, seg) + 1e-12)
        r = float(np.clip(r, 1e-3, 1 - 1e-3))
        vals.append(10 * np.log10(r / (1 - r)))
    return float(np.mean(vals)) if vals else 0.0


def _glottal_descriptors(flow, f0, voiced):
    """Median NAQ and H1-H2 over voiced frames, each measured from a short
    (~4-period) segment of `flow` centred on that frame with its own local
    F0 - not a single whole-utterance FFT/median, which mixes pitch and
    voice-quality changes across the clip and gets dragged around by
    unvoiced/silent audio."""
    naqs, h1h2s = [], []
    for i in np.flatnonzero(voiced):
        f0_i = f0[i]
        if not np.isfinite(f0_i) or f0_i <= 0:
            continue
        t0 = SR / f0_i
        half = int(round(2 * t0))
        c = i * F0_HOP
        seg = flow[max(0, c - half):c + half]
        if len(seg) < int(round(3 * t0)) or not np.any(seg):
            continue

        d_min = float(np.min(np.diff(seg)))
        if d_min < 0:
            naqs.append(float(np.ptp(seg) / (abs(d_min) * t0)))

        n_fft = max(4096, 1 << int(np.ceil(np.log2(len(seg)))))
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, 1 / SR)

        def harmonic(k):
            band = (freqs > (k - 0.2) * f0_i) & (freqs < (k + 0.2) * f0_i)
            return 20 * np.log10(spec[band].max() + 1e-9) if band.any() else None

        h1, h2 = harmonic(1), harmonic(2)
        if h1 is not None and h2 is not None:
            h1h2s.append(h1 - h2)

    naq = float(np.median(naqs)) if naqs else 0.0
    h1h2 = float(np.median(h1h2s)) if h1h2s else 0.0
    return [naq, h1h2]


def _voiced_runs(voiced):
    """Contiguous frame ranges [start, end) of >=2 frames where voiced is True."""
    idx = np.flatnonzero(voiced)
    if len(idx) == 0:
        return
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = idx[np.r_[0, breaks + 1]]
    ends = idx[np.r_[breaks, len(idx) - 1]] + 1
    for start, end in zip(starts, ends):
        if end - start >= 2:
            yield int(start), int(end)


def _run_gcis(flow, f0, start, end):
    """Glottal closure instants (sample indices into `flow`) inside one
    voiced run, as negative peaks of the flow derivative."""
    f0_run = f0[start:end]
    f0_run = f0_run[np.isfinite(f0_run) & (f0_run > 0)]
    if len(f0_run) == 0:
        return np.array([], dtype=int)
    t0 = SR / np.median(f0_run)
    lo, hi = start * F0_HOP, min(len(flow), end * F0_HOP)
    d = -np.diff(flow[lo:hi])
    if len(d) < 3 or not np.any(d):
        return np.array([], dtype=int)
    peaks, _ = find_peaks(d, distance=max(1, int(round(0.7 * t0))), prominence=0.3 * d.max())
    return peaks + lo


def _local_t0(f0, sample):
    frame = min(max(int(round(sample / F0_HOP)), 0), len(f0) - 1)
    val = f0[frame]
    return SR / val if np.isfinite(val) and val > 0 else None


def _cycle_perturbation(y, flow, f0, voiced, amplitude):
    """Cycle-to-cycle perturbation between consecutive glottal closure
    instants: period-to-period (jitter, amplitude=False) or peak-amplitude-
    to-peak-amplitude (shimmer, amplitude=True). Only pairs of consecutive
    cycles within the same voiced run, each within 0.5-2x the local period,
    are compared, so an unvoiced gap or an octave slip can't inflate it."""
    diffs, pool, cycles = [], [], set()
    for run_id, (start, end) in enumerate(_voiced_runs(voiced)):
        gcis = _run_gcis(flow, f0, start, end)
        if len(gcis) < 3:
            continue
        periods = np.diff(gcis)
        if amplitude:
            values = np.array([np.max(np.abs(y[gcis[k]:gcis[k + 1]]))
                                for k in range(len(periods))])
        else:
            values = periods.astype(float)
        for k in range(len(periods) - 1):
            t0 = _local_t0(f0, gcis[k])
            if t0 is None:
                continue
            if not (0.5 * t0 <= periods[k] <= 2 * t0 and 0.5 * t0 <= periods[k + 1] <= 2 * t0):
                continue
            diffs.append(abs(values[k] - values[k + 1]))
            pool.extend((values[k], values[k + 1]))
            cycles.update({(run_id, k), (run_id, k + 1)})
    if len(cycles) < 3 or not diffs:
        return 0.0
    mean_pool = np.mean(pool)
    return float(np.mean(diffs) / mean_pool) if mean_pool else 0.0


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

    out += [
        _cycle_perturbation(y, flow, f0, voiced, amplitude=False),
        _cycle_perturbation(y, flow, f0, voiced, amplitude=True),
        _hnr(y, f0, voiced),
    ]

    stft = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    out += _mean_std(librosa.feature.rms(S=stft, frame_length=N_FFT)[0])
    out += _mean_std(librosa.feature.spectral_centroid(S=stft, sr=SR)[0])
    out += _mean_std(librosa.feature.spectral_rolloff(S=stft, sr=SR)[0])
    out += _mean_std(np.sqrt((np.diff(stft, axis=1) ** 2).sum(0)))
    out += _mean_std(librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0])

    out += _glottal_descriptors(flow, f0, voiced)
    out.append(float(np.mean(voiced)))

    vec = np.asarray(out, dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
