# Plan 1 — ML Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Python package `ser` that downloads the emotional-speech corpora, extracts features, trains five model families per language and multilingual on CPU, and writes evaluation JSON plus exported weights for the API and web app.

**Architecture:** One package with three layers — `ser.data` (corpora → manifest with speaker-independent splits), `ser.features` (pure functions on a 16 kHz waveform, shared with the API), `ser.models` (one `nn.Module` per file behind a `build_model` registry). `ser.train`, `ser.evaluate` and `ser.export` are thin CLIs over those layers. Features are cached on disk so every architecture trains from the same arrays.

**Tech Stack:** Python 3.11 (uv-managed venv), PyTorch + torchvision (CPU wheels), librosa, soundfile, scipy, scikit-learn, pandas, joblib, pytest.

**Spec:** `docs/superpowers/specs/2026-09-22-voice-emotion-recognition-design.md`

**Sibling plans:** `2026-09-22-plan-2-api-web-deploy.md` (consumes `ser.features`, `api/weights/`, `web/public/stats/`), `2026-09-22-plan-3-presentation.md`.

## Global Constraints

- Audio is 16 kHz mono float32, peak-normalised, padded or centre-cropped to 3.0 s for the CNNs.
- Log-mel: 64 mel bands, 25 ms window (`n_fft=400`), 10 ms hop (`hop=160`), dB-scaled, per-utterance standardised → shape `(64, 301)`.
- Unified label order, everywhere: `anger, disgust, fear, happiness, sadness, surprise, neutral`.
- Splits are speaker-independent. No speaker may appear in two splits. Splits are deterministic (seed 1337) and saved to disk.
- The laryngogram is *estimated* (IAIF inverse filtering). Never call it measured.
- `ser.features` must not import torch — the API imports it on the request path.
- All randomness seeded with 1337.
- CPU only in this plan. No code path may require CUDA.
- Commit after every task. Commit messages end with `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>`.

## File Structure

```
pyproject.toml                 package metadata, deps, pytest config
ser/__init__.py
ser/config.py                  constants: SR, N_MELS, LABELS, paths, SEED
ser/features/__init__.py       re-exports the public feature functions
ser/features/audio.py          load_audio, fix_length
ser/features/melspec.py        log_mel
ser/features/glottal.py        glottal_flow (IAIF), f0_contour
ser/features/handcrafted.py    feature_vector, FEATURE_NAMES
ser/data/__init__.py
ser/data/corpora.py            Utterance, one parse_<corpus>() per corpus, CORPORA registry
ser/data/download.py           download + extract, CLI
ser/data/manifest.py           build_manifest -> data/manifest.csv
ser/data/splits.py             assign_splits, cv_folds
ser/data/cache.py              build_cache -> data/cache/{mel,feat}/<utt_id>.npy
ser/models/__init__.py         build_model registry, ARCHS
ser/models/scratch_cnn.py
ser/models/resnet_ft.py
ser/models/dilated_cnn.py
ser/models/mlp.py
ser/models/fusion_cnn.py      two-branch spectrogram + handcrafted features (Task 11)
ser/egg_validation.py          IAIF estimate vs EmoDB's measured laryngogram (Task 12)
ser/torch_data.py              MelDataset, FeatDataset, spec_augment
ser/train.py                   train_run(), CLI
ser/evaluate.py                metrics, latency, stats JSON, cross-lingual matrix
ser/export.py                  runs/ -> api/weights/
scripts/run_all.sh             every (arch, language) run
tests/                         mirrors the package
```

---

### Task 1: Project scaffold and config

**Files:**
- Create: `pyproject.toml`, `ser/__init__.py`, `ser/config.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `ser.config.SR: int = 16000`, `CLIP_SECONDS: float = 3.0`, `CLIP_SAMPLES: int = 48000`, `N_MELS = 64`, `N_FFT = 400`, `HOP = 160`, `MEL_FRAMES = 301`, `LABELS: list[str]`, `EXTRA_LABELS: list[str]`, `SEED = 1337`, `DATA_DIR`, `CACHE_DIR`, `RUNS_DIR`, `WEIGHTS_DIR`, `STATS_DIR` (all `pathlib.Path`, relative to repo root), `LANGUAGES: list[str] = ["de", "en", "es", "pt"]`.

- [ ] **Step 1: Create the environment**

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
```

- [ ] **Step 2: Write `pyproject.toml`**

```toml
[project]
name = "ser"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "numpy<2.3",
  "scipy",
  "librosa>=0.10.2",
  "soundfile",
  "pandas",
  "scikit-learn",
  "joblib",
  "tqdm",
  "requests",
]

[project.optional-dependencies]
train = ["torch", "torchvision"]
dev = ["pytest"]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
include = ["ser*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["slow: needs downloaded data or long runtime"]
addopts = "-m 'not slow'"
```

- [ ] **Step 3: Install (CPU torch wheels)**

```bash
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[train,dev]"
python -c "import torch, librosa; print(torch.__version__, torch.cuda.is_available(), librosa.__version__)"
```
Expected: a version ending in `+cpu`, `False`, and a librosa version.

- [ ] **Step 4: Write the failing test** — `tests/test_config.py`

```python
from ser import config


def test_label_order_is_fixed():
    assert config.LABELS == [
        "anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral",
    ]


def test_mel_frames_match_clip_length():
    assert config.CLIP_SAMPLES == int(config.SR * config.CLIP_SECONDS)
    assert config.MEL_FRAMES == 1 + config.CLIP_SAMPLES // config.HOP
```

Run: `pytest tests/test_config.py -v` — Expected: FAIL, `ModuleNotFoundError: ser.config`.

- [ ] **Step 5: Implement** — `ser/__init__.py` is empty; `ser/config.py`:

```python
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SR = 16000
CLIP_SECONDS = 3.0
CLIP_SAMPLES = int(SR * CLIP_SECONDS)
N_MELS = 64
N_FFT = 400          # 25 ms
HOP = 160            # 10 ms
MEL_FRAMES = 1 + CLIP_SAMPLES // HOP

LABELS = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]
EXTRA_LABELS = ["boredom", "calm"]   # kept only in single-corpus language models
LANGUAGES = ["de", "en", "es", "pt"]
SEED = 1337

DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
RUNS_DIR = ROOT / "runs"
WEIGHTS_DIR = ROOT / "api" / "weights"
STATS_DIR = ROOT / "web" / "public" / "stats"
```

- [ ] **Step 6: Run** `pytest tests/test_config.py -v` — Expected: 2 passed.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml ser tests
git commit -m "feat: project scaffold and config"
```

---

### Task 2: Audio loading and log-mel spectrogram

**Files:**
- Create: `ser/features/__init__.py`, `ser/features/audio.py`, `ser/features/melspec.py`, `tests/features/test_audio_mel.py`, `tests/conftest.py`

**Interfaces:**
- Produces:
  - `load_audio(src: str | Path | bytes) -> np.ndarray` — float32, mono, 16 kHz, peak-normalised to 0.97; raises `ValueError("audio too short")` under 0.5 s.
  - `fix_length(y: np.ndarray, n: int = CLIP_SAMPLES) -> np.ndarray` — zero-pads symmetrically or centre-crops.
  - `log_mel(y: np.ndarray, fixed: bool = True) -> np.ndarray` — float32 `(64, 301)` when `fixed`, else `(64, T)`; standardised to zero mean / unit variance.
  - test fixture `vowel` (in `tests/conftest.py`): `(y, f0)` — a 1 s synthetic vowel at 120 Hz.

- [ ] **Step 1: Write the shared fixture** — `tests/conftest.py`

```python
import numpy as np
import pytest
from scipy.signal import lfilter

SR = 16000


def _resonator(freq, bw, sr=SR):
    r = np.exp(-np.pi * bw / sr)
    theta = 2 * np.pi * freq / sr
    return [1.0], [1.0, -2 * r * np.cos(theta), r * r]


@pytest.fixture
def vowel():
    """1 s synthetic /a/: Rosenberg-like pulse train at 120 Hz through two formants."""
    f0 = 120.0
    period = int(SR / f0)
    n_open = int(0.6 * period)
    pulse = np.zeros(period)
    t = np.arange(n_open) / n_open
    pulse[:n_open] = 0.5 * (1 - np.cos(np.pi * t)) * (t < 0.67) + np.cos(
        np.pi * (t - 0.67) / 0.66
    ) * (t >= 0.67)
    flow = np.tile(pulse, SR // period + 1)[:SR]
    excitation = np.diff(flow, prepend=0.0)
    y = excitation
    for f, bw in ((700, 90), (1200, 110)):
        b, a = _resonator(f, bw)
        y = lfilter(b, a, y)
    y = (y / np.max(np.abs(y)) * 0.9).astype(np.float32)
    return y, f0
```

- [ ] **Step 2: Write the failing tests** — `tests/features/test_audio_mel.py`

```python
import io

import numpy as np
import pytest
import soundfile as sf

from ser import config
from ser.features import fix_length, load_audio, log_mel


def test_load_audio_resamples_and_normalises(tmp_path, vowel):
    y, _ = vowel
    stereo_44k = np.stack([np.interp(np.linspace(0, len(y), 44100), np.arange(len(y)), y)] * 2, axis=1)
    path = tmp_path / "a.wav"
    sf.write(path, stereo_44k * 0.1, 44100)
    out = load_audio(path)
    assert out.dtype == np.float32 and out.ndim == 1
    assert abs(len(out) - config.SR) <= 2
    assert np.max(np.abs(out)) == pytest.approx(0.97, abs=1e-3)


def test_load_audio_accepts_bytes(vowel):
    buf = io.BytesIO()
    sf.write(buf, vowel[0], config.SR, format="WAV")
    assert len(load_audio(buf.getvalue())) == config.SR


def test_load_audio_rejects_short():
    buf = io.BytesIO()
    sf.write(buf, np.zeros(1000, dtype=np.float32) + 0.1, config.SR, format="WAV")
    with pytest.raises(ValueError, match="too short"):
        load_audio(buf.getvalue())


def test_fix_length_pads_and_crops():
    assert len(fix_length(np.ones(100, dtype=np.float32))) == config.CLIP_SAMPLES
    long = np.arange(config.CLIP_SAMPLES + 10, dtype=np.float32)
    out = fix_length(long)
    assert len(out) == config.CLIP_SAMPLES and out[0] == 5


def test_log_mel_shape_and_standardisation(vowel):
    m = log_mel(vowel[0])
    assert m.shape == (config.N_MELS, config.MEL_FRAMES) and m.dtype == np.float32
    assert abs(m.mean()) < 1e-3 and m.std() == pytest.approx(1.0, abs=1e-2)


def test_log_mel_is_deterministic(vowel):
    assert np.array_equal(log_mel(vowel[0]), log_mel(vowel[0]))
```

Run: `pytest tests/features/test_audio_mel.py -v` — Expected: FAIL on import.

- [ ] **Step 3: Implement `ser/features/audio.py`**

```python
import io
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from ser.config import CLIP_SAMPLES, SR

MIN_SECONDS = 0.5


def load_audio(src) -> np.ndarray:
    handle = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(Path(src))
    y, sr = sf.read(handle, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    if len(y) < MIN_SECONDS * SR:
        raise ValueError("audio too short")
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / peak * 0.97
    return y.astype(np.float32)


def fix_length(y: np.ndarray, n: int = CLIP_SAMPLES) -> np.ndarray:
    if len(y) >= n:
        start = (len(y) - n) // 2
        return y[start:start + n]
    pad = n - len(y)
    return np.pad(y, (pad // 2, pad - pad // 2))
```

- [ ] **Step 4: Implement `ser/features/melspec.py`**

```python
import librosa
import numpy as np

from ser.config import HOP, N_FFT, N_MELS, SR
from ser.features.audio import fix_length


def log_mel(y: np.ndarray, fixed: bool = True) -> np.ndarray:
    if fixed:
        y = fix_length(y)
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, fmin=50, fmax=SR // 2
    )
    db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
    db = (db - db.mean()) / (db.std() + 1e-6)
    return db.astype(np.float32)
```

- [ ] **Step 5: `ser/features/__init__.py`**

```python
from ser.features.audio import fix_length, load_audio
from ser.features.melspec import log_mel

__all__ = ["fix_length", "load_audio", "log_mel"]
```

- [ ] **Step 6: Run** `pytest tests/features/test_audio_mel.py -v` — Expected: 6 passed.

- [ ] **Step 7: Commit** — `git add ser tests && git commit -m "feat: audio loading and log-mel features"`

---

### Task 3: Estimated laryngogram (IAIF) and F0

**Files:**
- Create: `ser/features/glottal.py`, `tests/features/test_glottal.py`
- Modify: `ser/features/__init__.py`

**Interfaces:**
- Produces:
  - `glottal_flow(y: np.ndarray, sr: int = SR) -> np.ndarray` — same length as `y`, float32, peak-normalised; IAIF estimate of the glottal volume-velocity waveform.
  - `f0_contour(y: np.ndarray, sr: int = SR) -> tuple[np.ndarray, np.ndarray]` — `(f0_hz, voiced)` at a 20 ms hop (`F0_HOP = 320`); `f0_hz` is `nan` where unvoiced, `voiced` is bool.
  - `F0_HOP: int = 320`

Background for the implementer: IAIF (Alku, 1992) separates the glottal source from the vocal-tract filter by alternating low-order LPC (models the glottal spectral tilt) and high-order LPC (models the formants), inverse-filtering the speech with each estimate, and integrating to undo lip radiation. It runs frame-wise with overlap-add.

- [ ] **Step 1: Write the failing tests** — `tests/features/test_glottal.py`

```python
import numpy as np

from ser.features.glottal import F0_HOP, f0_contour, glottal_flow

SR = 16000


def _autocorr_at(x, lag):
    x = x - x.mean()
    return float(np.dot(x[:-lag], x[lag:]) / (np.dot(x, x) + 1e-12))


def test_glottal_flow_shape_and_finite(vowel):
    y, _ = vowel
    g = glottal_flow(y)
    assert g.shape == y.shape and g.dtype == np.float32
    assert np.all(np.isfinite(g)) and np.max(np.abs(g)) <= 1.0 + 1e-6


def test_glottal_flow_is_periodic_at_f0(vowel):
    y, f0 = vowel
    g = glottal_flow(y)[2000:-2000]
    assert _autocorr_at(g, int(SR / f0)) > 0.6


def test_glottal_flow_removes_formants(vowel):
    """The estimate must be smoother than speech: less energy above 1 kHz."""
    y, _ = vowel
    g = glottal_flow(y)

    def high_ratio(x):
        spec = np.abs(np.fft.rfft(x)) ** 2
        freqs = np.fft.rfftfreq(len(x), 1 / SR)
        return spec[freqs > 1000].sum() / spec.sum()

    assert high_ratio(g) < 0.5 * high_ratio(y)


def test_glottal_flow_handles_silence():
    g = glottal_flow(np.zeros(SR, dtype=np.float32))
    assert np.all(g == 0)


def test_f0_contour_tracks_pitch(vowel):
    y, f0 = vowel
    hz, voiced = f0_contour(y)
    assert len(hz) == len(voiced) == 1 + len(y) // F0_HOP
    assert voiced.mean() > 0.8
    assert abs(np.nanmedian(hz) - f0) < 5
```

Run: `pytest tests/features/test_glottal.py -v` — Expected: FAIL on import.

- [ ] **Step 2: Implement `ser/features/glottal.py`**

```python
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
    g1 = _lpc(x, 1)                                   # coarse glottal tilt
    vt1 = _lpc(lfilter(g1, [1.0], x), p_vt)           # first vocal-tract estimate
    flow1 = _integrate(lfilter(vt1, [1.0], x))
    g2 = _lpc(flow1, p_gl)                            # refined glottal model
    vt2 = _lpc(_integrate(lfilter(g2, [1.0], x)), p_vt)
    return _integrate(lfilter(vt2, [1.0], x))


def glottal_flow(y: np.ndarray, sr: int = SR) -> np.ndarray:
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


def f0_contour(y: np.ndarray, sr: int = SR):
    f0, voiced, _ = librosa.pyin(
        y, fmin=65, fmax=500, sr=sr, frame_length=1024, hop_length=F0_HOP
    )
    return f0.astype(np.float32), voiced.astype(bool)
```

- [ ] **Step 3: Run** `pytest tests/features/test_glottal.py -v` — Expected: 5 passed. If `test_glottal_flow_removes_formants` fails, the LPC order is wrong — check `p_vt == 18` at 16 kHz before touching the threshold.

- [ ] **Step 4: Export** — append to `ser/features/__init__.py`:

```python
from ser.features.glottal import F0_HOP, f0_contour, glottal_flow

__all__ += ["F0_HOP", "f0_contour", "glottal_flow"]
```

- [ ] **Step 5: Commit** — `git add ser tests && git commit -m "feat: IAIF glottal flow estimate and F0 contour"`

---

### Task 4: Handcrafted feature vector

**Files:**
- Create: `ser/features/handcrafted.py`, `tests/features/test_handcrafted.py`
- Modify: `ser/features/__init__.py`

**Interfaces:**
- Consumes: `glottal_flow`, `f0_contour`, `F0_HOP`.
- Produces:
  - `FEATURE_NAMES: list[str]` — length 73.
  - `feature_vector(y, f0=None, voiced=None, flow=None) -> np.ndarray` — float32 `(73,)`, always finite. The optional arguments let a caller that has already computed F0 and glottal flow (the API does, for display) avoid recomputing them.

Layout (73): MFCC 13 mean + 13 std, ΔMFCC 13 mean + 13 std (52) · F0 mean, std, min, max, range (5) · jitter, shimmer, HNR (3) · RMS mean, std (2) · spectral centroid, rolloff, flux × mean, std (6) · ZCR mean, std (2) · NAQ, H1–H2 (2) · voiced ratio (1). NAQ and H1–H2 are the standard amplitude-domain and spectral correlates of open quotient; they are what the spec calls "glottal descriptors".

- [ ] **Step 1: Write the failing tests** — `tests/features/test_handcrafted.py`

```python
import numpy as np

from ser.features.handcrafted import FEATURE_NAMES, feature_vector


def test_vector_matches_names_and_is_finite(vowel):
    v = feature_vector(vowel[0])
    assert v.shape == (len(FEATURE_NAMES),) == (73,)
    assert v.dtype == np.float32 and np.all(np.isfinite(v))


def test_f0_mean_is_plausible(vowel):
    y, f0 = vowel
    v = dict(zip(FEATURE_NAMES, feature_vector(y)))
    assert abs(v["f0_mean"] - f0) < 5
    assert v["voiced_ratio"] > 0.8
    assert v["jitter"] < 0.02          # synthetic vowel is perfectly periodic


def test_unvoiced_input_is_finite():
    rng = np.random.default_rng(0)
    v = feature_vector((rng.standard_normal(16000) * 0.1).astype(np.float32))
    assert np.all(np.isfinite(v))


def test_precomputed_inputs_give_same_result(vowel):
    from ser.features import f0_contour, glottal_flow
    y, _ = vowel
    f0, voiced = f0_contour(y)
    a = feature_vector(y)
    b = feature_vector(y, f0=f0, voiced=voiced, flow=glottal_flow(y))
    assert np.allclose(a, b)
```

Run: `pytest tests/features/test_handcrafted.py -v` — Expected: FAIL on import.

- [ ] **Step 2: Implement `ser/features/handcrafted.py`**

```python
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
```

- [ ] **Step 3: Run** `pytest tests/features -v` — Expected: all feature tests pass.

- [ ] **Step 4: Export** — append to `ser/features/__init__.py`:

```python
from ser.features.handcrafted import FEATURE_NAMES, feature_vector

__all__ += ["FEATURE_NAMES", "feature_vector"]
```

- [ ] **Step 5: Verify the no-torch constraint**

Run: `python -c "import sys, ser.features; assert 'torch' not in sys.modules; print('ok')"` — Expected: `ok`.

- [ ] **Step 6: Commit** — `git add ser tests && git commit -m "feat: handcrafted feature vector"`

---

### Task 5: Corpora — download and parse

**Files:**
- Create: `ser/data/__init__.py`, `ser/data/corpora.py`, `ser/data/download.py`, `tests/data/test_corpora.py`
- Reference: `docs/datasets.md` (URLs, licences, caveats — already written)

**Interfaces:**
- Produces:
  - `Utterance(path: Path, speaker: str, sex: str | None, label: str)` — frozen dataclass; `sex ∈ {"f", "m", None}`; `label` is a unified label or one of `EXTRA_LABELS`.
  - `Corpus(language: str, fetch: Callable[[Path], None], parse: Callable[[Path], list[Utterance]], speaker_independent: bool)`
  - `CORPORA: dict[str, Corpus]` with keys `emodb` (de), `ravdess` (en), `cremad` (en), `mesd` (es), `emouerj` (pt).
  - CLI `python -m ser.data.download [name ...]` — fetches into `data/raw/<name>/`; skips a corpus whose directory already has WAVs.

Every parser uses `root.rglob("*.wav")`, so the archive's internal folder layout does not matter. Files whose name does not match the corpus pattern are skipped, never guessed.

Corpus facts (verified by download on 2026-09-22 unless marked):

| Corpus | Fetch | Filename → fields |
|---|---|---|
| EmoDB | `http://emodb.bilderbar.info/download/download.zip` (535 mono clips, 16 kHz) | `03a01Fa.wav`: chars 0–1 speaker, char 5 emotion: `W` anger, `L` boredom, `E` disgust, `A` **fear**, `F` happiness, `T` sadness, `N` neutral. Female speakers: 08, 09, 13, 14, 16. |
| RAVDESS | `https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content` (208 MB, 48 kHz) | `03-01-05-01-01-01-12.wav`: field 3 emotion `01` neutral, `02` calm, `03` happiness, `04` sadness, `05` anger, `06` fear, `07` disgust, `08` surprise; field 7 actor, odd = male, even = female. |
| CREMA-D | Hugging Face dataset `MahiA/CREMA-D`, WAV files only | `1001_DFA_ANG_XX.wav`: field 1 actor, field 3 `ANG`, `DIS`, `FEA`, `HAP`, `NEU`, `SAD`. Sex from `VideoDemographics.csv` in the GitHub repo. |
| MESD | Mendeley public API, dataset `cy34mh68j9`, one request per file | `Anger_F_A_abajo.wav`: field 1 emotion (`Anger, Disgust, Fear, Happiness, Neutral, Sadness`), field 2 voice `F`/`M`/`C` (child), field 3 word list `A`/`B`. **No speaker id.** |
| emoUERJ | `https://zenodo.org/api/records/5427549/files/emoUERJ.zip/content` (105 MB) | `m01h01.wav` *(scheme from the dataset description, not yet checked against the files)*: char 0 `m`/`w` sex, chars 1–2 speaker, char 3 `h` happiness, `a` anger, `s` sadness, `n` neutral. |

MESD has no speaker ids, so speaker independence cannot be guaranteed. Its pseudo-speaker is voice × word list (`F_A`, `F_B`, `M_A`, `M_B`, `C_A`, `C_B`), it is flagged `speaker_independent=False`, and that flag travels to the stats JSON so the web app can say so.

- [ ] **Step 1: Add the Hugging Face client** — in `pyproject.toml` `dependencies`, add `"huggingface_hub"`, then `uv pip install -e ".[train,dev]"`.

- [ ] **Step 2: Write the failing tests** — `tests/data/test_corpora.py`

```python
from ser.data.corpora import CORPORA


def _touch(root, *names):
    for n in names:
        p = root / "nested" / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()


def _one(name, root):
    out = CORPORA[name].parse(root)
    assert len(out) == 1
    return out[0]


def test_emodb_a_means_fear_not_anger(tmp_path):
    _touch(tmp_path, "03a01Aa.wav")
    u = _one("emodb", tmp_path)
    assert (u.speaker, u.sex, u.label) == ("03", "m", "fear")


def test_emodb_female_speaker_and_boredom(tmp_path):
    _touch(tmp_path, "08b02Lb.wav")
    u = _one("emodb", tmp_path)
    assert (u.speaker, u.sex, u.label) == ("08", "f", "boredom")


def test_ravdess(tmp_path):
    _touch(tmp_path, "03-01-08-02-01-01-12.wav")
    u = _one("ravdess", tmp_path)
    assert (u.speaker, u.sex, u.label) == ("12", "f", "surprise")


def test_ravdess_skips_song_files(tmp_path):
    _touch(tmp_path, "03-02-05-01-01-01-01.wav")     # vocal channel 02 = song
    assert CORPORA["ravdess"].parse(tmp_path) == []


def test_cremad_with_demographics(tmp_path):
    _touch(tmp_path, "1001_DFA_ANG_XX.wav")
    (tmp_path / "VideoDemographics.csv").write_text("ActorID,Age,Sex,Race,Ethnicity\n1001,51,Male,Caucasian,Not Hispanic\n")
    u = _one("cremad", tmp_path)
    assert (u.speaker, u.sex, u.label) == ("1001", "m", "anger")


def test_mesd_pseudo_speaker(tmp_path):
    _touch(tmp_path, "Happiness_C_B_cama.wav")
    u = _one("mesd", tmp_path)
    assert (u.speaker, u.sex, u.label) == ("C_B", None, "happiness")
    assert CORPORA["mesd"].speaker_independent is False


def test_emouerj(tmp_path):
    _touch(tmp_path, "w03s02.wav")
    u = _one("emouerj", tmp_path)
    assert (u.speaker, u.sex, u.label) == ("w03", "f", "sadness")


def test_unparseable_names_are_skipped(tmp_path):
    _touch(tmp_path, "README.wav", "notes_final.wav")
    for corpus in CORPORA.values():
        assert corpus.parse(tmp_path) == []


def test_languages():
    assert {k: c.language for k, c in CORPORA.items()} == {
        "emodb": "de", "ravdess": "en", "cremad": "en", "mesd": "es", "emouerj": "pt"}
```

Run: `pytest tests/data/test_corpora.py -v` — Expected: FAIL on import.

- [ ] **Step 3: Implement `ser/data/corpora.py`** (`ser/data/__init__.py` is empty)

```python
import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ser.data import download as dl


@dataclass(frozen=True)
class Utterance:
    path: Path
    speaker: str
    sex: str | None
    label: str


@dataclass(frozen=True)
class Corpus:
    language: str
    fetch: Callable[[Path], None]
    parse: Callable[[Path], list[Utterance]]
    speaker_independent: bool = True


def _wavs(root: Path):
    return sorted(root.rglob("*.wav"))


_EMODB = {"W": "anger", "L": "boredom", "E": "disgust", "A": "fear",
          "F": "happiness", "T": "sadness", "N": "neutral"}
_EMODB_FEMALE = {"08", "09", "13", "14", "16"}


def parse_emodb(root):
    out = []
    for p in _wavs(root):
        m = re.fullmatch(r"(\d{2})[ab]\d{2}([WLEAFTN])[a-z]", p.stem)
        if m:
            spk = m.group(1)
            out.append(Utterance(p, spk, "f" if spk in _EMODB_FEMALE else "m", _EMODB[m.group(2)]))
    return out


_RAVDESS = {"01": "neutral", "02": "calm", "03": "happiness", "04": "sadness",
            "05": "anger", "06": "fear", "07": "disgust", "08": "surprise"}


def parse_ravdess(root):
    out = []
    for p in _wavs(root):
        m = re.fullmatch(r"03-01-(\d{2})-\d{2}-\d{2}-\d{2}-(\d{2})", p.stem)
        if m and m.group(1) in _RAVDESS:
            actor = m.group(2)
            out.append(Utterance(p, actor, "m" if int(actor) % 2 else "f", _RAVDESS[m.group(1)]))
    return out


_CREMAD = {"ANG": "anger", "DIS": "disgust", "FEA": "fear",
           "HAP": "happiness", "NEU": "neutral", "SAD": "sadness"}


def parse_cremad(root):
    sex = {}
    for demo in root.rglob("VideoDemographics.csv"):
        with open(demo, newline="") as fh:
            sex = {r["ActorID"]: r["Sex"][0].lower() for r in csv.DictReader(fh)}
    out = []
    for p in _wavs(root):
        m = re.fullmatch(r"(\d{4})_[A-Z]{3}_([A-Z]{3})_[A-Z]{2}", p.stem)
        if m and m.group(2) in _CREMAD:
            out.append(Utterance(p, m.group(1), sex.get(m.group(1)), _CREMAD[m.group(2)]))
    return out


_MESD = {"Anger": "anger", "Disgust": "disgust", "Fear": "fear",
         "Happiness": "happiness", "Neutral": "neutral", "Sadness": "sadness"}


def parse_mesd(root):
    out = []
    for p in _wavs(root):
        m = re.fullmatch(r"([A-Za-z]+)_([FMC])_([AB])_.+", p.stem)
        if m and m.group(1) in _MESD:
            voice = m.group(2)
            out.append(Utterance(p, f"{voice}_{m.group(3)}", {"F": "f", "M": "m"}.get(voice), _MESD[m.group(1)]))
    return out


_EMOUERJ = {"h": "happiness", "a": "anger", "s": "sadness", "n": "neutral"}


def parse_emouerj(root):
    out = []
    for p in _wavs(root):
        m = re.fullmatch(r"([mw])(\d{2})([hasn])\d{2}", p.stem)
        if m:
            out.append(Utterance(p, m.group(1) + m.group(2), "f" if m.group(1) == "w" else "m",
                                 _EMOUERJ[m.group(3)]))
    return out


CORPORA = {
    "emodb": Corpus("de", dl.fetch_emodb, parse_emodb),
    "ravdess": Corpus("en", dl.fetch_ravdess, parse_ravdess),
    "cremad": Corpus("en", dl.fetch_cremad, parse_cremad),
    "mesd": Corpus("es", dl.fetch_mesd, parse_mesd, speaker_independent=False),
    "emouerj": Corpus("pt", dl.fetch_emouerj, parse_emouerj),
}
```

- [ ] **Step 4: Implement `ser/data/download.py`**

```python
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from ser.config import DATA_DIR

_UA = {"User-Agent": "ser-course-project/0.1"}


def _download(url: str, dest: Path, headers=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60, headers={**_UA, **(headers or {})}) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as fh, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
                bar.update(len(chunk))


def _fetch_zip(url: str, root: Path):
    archive = root / "_archive.zip"
    _download(url, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    archive.unlink()


def fetch_emodb(root: Path):
    _fetch_zip("http://emodb.bilderbar.info/download/download.zip", root)


def fetch_ravdess(root: Path):
    _fetch_zip("https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content", root)


def fetch_emouerj(root: Path):
    _fetch_zip("https://zenodo.org/api/records/5427549/files/emoUERJ.zip/content", root)


def fetch_cremad(root: Path):
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id="MahiA/CREMA-D", repo_type="dataset",
                      allow_patterns=["*.wav"], local_dir=root)
    _download("https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/VideoDemographics.csv",
              root / "VideoDemographics.csv")


def fetch_mesd(root: Path):
    api = "https://data.mendeley.com/public-api/datasets/cy34mh68j9"
    meta = requests.get(api, timeout=60, headers={
        **_UA, "Accept": "application/vnd.mendeley-public-dataset.1+json"}).json()
    for f in meta["files"]:
        if f["filename"].lower().endswith(".wav") and not (root / f["filename"]).exists():
            _download(f["content_details"]["download_url"], root / f["filename"])


if __name__ == "__main__":
    from ser.data.corpora import CORPORA

    for name in sys.argv[1:] or list(CORPORA):
        root = DATA_DIR / "raw" / name
        if root.exists() and any(root.rglob("*.wav")):
            print(f"{name}: already present")
            continue
        root.mkdir(parents=True, exist_ok=True)
        print(f"{name}: downloading")
        CORPORA[name].fetch(root)
```

- [ ] **Step 5: Run** `pytest tests/data/test_corpora.py -v` — Expected: 9 passed.

- [ ] **Step 6: Download for real and verify the counts**

Run: `python -m ser.data.download`, then:

```bash
python - <<'EOF'
from collections import Counter
from ser.config import DATA_DIR
from ser.data.corpora import CORPORA
for name, c in CORPORA.items():
    u = c.parse(DATA_DIR / "raw" / name)
    wavs = len(list((DATA_DIR / "raw" / name).rglob("*.wav")))
    print(f"{name:8s} parsed {len(u):5d} / {wavs:5d} wavs  speakers {len({x.speaker for x in u}):3d}  {dict(Counter(x.label for x in u))}")
EOF
```

Expected: emodb 535 / 10 speakers (anger 127, boredom 81, disgust 46, fear 69, happiness 71, sadness 62, neutral 79) · ravdess 1440 / 24 · cremad 7442 / 91 · mesd ≈ 1150 / 6 pseudo-speakers · emouerj 377 / 8 speakers, 4 labels.

If `parsed` is well below `wavs` for a corpus, the filename pattern is wrong — this is most likely for **emoUERJ** (its scheme is unverified) and for the Mendeley JSON field names in `fetch_mesd`. Print ten real filenames (or the raw JSON keys), fix the regex or field names and the corresponding test, and re-run. Do not loosen a regex until it matches everything; match the real scheme.

- [ ] **Step 7: Record the verified counts** in `docs/datasets.md` under "Verified counts", and correct any scheme described there that turned out wrong.

- [ ] **Step 8: Commit** — `git add pyproject.toml ser tests docs && git commit -m "feat: corpus download and filename parsers"`

---

### Task 6: Manifest and speaker-independent splits

**Files:**
- Create: `ser/data/manifest.py`, `ser/data/splits.py`, `tests/data/test_splits.py`

**Interfaces:**
- Consumes: `ser.data.corpora.CORPORA: dict[str, Corpus]`, `Utterance` (Task 5).
- Produces:
  - `build_manifest() -> pd.DataFrame` — columns `utt_id, path, corpus, language, speaker, sex, label, speaker_independent, split`; written to `data/manifest.csv`. `speaker` is globally unique (`"<corpus>:<id>"`). CLI: `python -m ser.data.manifest`.
  - `assign_splits(df, seed=SEED) -> pd.DataFrame` — adds `split ∈ {train, val, test}`, partitioning speakers roughly 70/15/15 **within each corpus**, stratified by sex where known.
  - `cv_folds(df, k=5, seed=SEED) -> list[tuple[np.ndarray, np.ndarray]]` — speaker-grouped `(train_idx, test_idx)` positional indices.
  - `load_manifest() -> pd.DataFrame`
  - `select(df, language: str) -> pd.DataFrame` — rows and label set for one run: a language code, or `"multi"` for all languages restricted to `LABELS`.
  - `classes_for(df_selected) -> list[str]` — labels present, in `LABELS + EXTRA_LABELS` order.
  - `SMALL_SPEAKER_THRESHOLD = 12` — at or below this, a language is evaluated with `cv_folds`.

- [ ] **Step 1: Write the failing tests** — `tests/data/test_splits.py`

```python
import numpy as np
import pandas as pd

from ser.config import LABELS
from ser.data.manifest import classes_for, select
from ser.data.splits import assign_splits, cv_folds


def _fake(n_speakers=20, per=12, corpus="c", language="de", labels=LABELS):
    rows = []
    for s in range(n_speakers):
        for i in range(per):
            rows.append(dict(
                utt_id=f"{corpus}_{s}_{i}", path="x.wav", corpus=corpus, language=language,
                speaker=f"{corpus}:{s}", sex="f" if s % 2 else "m", label=labels[i % len(labels)],
            ))
    return pd.DataFrame(rows)


def test_no_speaker_in_two_splits():
    df = assign_splits(_fake())
    per_speaker = df.groupby("speaker")["split"].nunique()
    assert (per_speaker == 1).all()
    assert set(df["split"]) == {"train", "val", "test"}


def test_split_proportions_and_sex_balance():
    df = assign_splits(_fake(n_speakers=40))
    spk = df.drop_duplicates("speaker")
    counts = spk["split"].value_counts()
    assert counts["train"] == 28 and counts["val"] == 6 and counts["test"] == 6
    assert set(spk[spk.split == "test"]["sex"]) == {"f", "m"}


def test_splits_are_deterministic():
    a, b = assign_splits(_fake()), assign_splits(_fake())
    assert (a["split"] == b["split"]).all()


def test_each_corpus_split_independently():
    df = assign_splits(pd.concat([_fake(corpus="a"), _fake(corpus="b", n_speakers=10)]))
    for corpus in ("a", "b"):
        assert set(df[df.corpus == corpus]["split"]) == {"train", "val", "test"}


def test_cv_folds_are_speaker_disjoint_and_cover_everything():
    df = _fake(n_speakers=10)
    folds = cv_folds(df, k=5)
    assert len(folds) == 5
    seen = np.concatenate([te for _, te in folds])
    assert sorted(seen) == list(range(len(df)))
    for tr, te in folds:
        assert not set(df.iloc[tr]["speaker"]) & set(df.iloc[te]["speaker"])


def test_select_multi_drops_extra_labels():
    df = pd.concat([_fake(language="de", labels=["anger", "boredom"]),
                    _fake(corpus="e", language="en", labels=["anger", "calm", "surprise"])])
    multi = select(df, "multi")
    assert set(multi["label"]) == {"anger", "surprise"}
    assert classes_for(select(df, "de")) == ["anger", "boredom"]
```

Run: `pytest tests/data/test_splits.py -v` — Expected: FAIL on import.

- [ ] **Step 2: Implement `ser/data/splits.py`**

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from ser.config import SEED

SMALL_SPEAKER_THRESHOLD = 12


def _partition(speakers, rng):
    speakers = list(speakers)
    rng.shuffle(speakers)
    n = len(speakers)
    n_test = max(1, round(0.15 * n))
    n_val = max(1, round(0.15 * n))
    return {
        **{s: "test" for s in speakers[:n_test]},
        **{s: "val" for s in speakers[n_test:n_test + n_val]},
        **{s: "train" for s in speakers[n_test + n_val:]},
    }


def assign_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    df = df.copy()
    mapping = {}
    for corpus, part in sorted(df.groupby("corpus"), key=lambda kv: kv[0]):
        rng = np.random.default_rng(seed)
        spk = part.drop_duplicates("speaker").sort_values("speaker")
        for _, group in sorted(spk.groupby(spk["sex"].fillna("u")), key=lambda kv: kv[0]):
            if len(group) < 3:          # too few to stratify: handled with the rest
                continue
            mapping.update(_partition(group["speaker"], rng))
        rest = [s for s in spk["speaker"] if s not in mapping]
        if rest:
            mapping.update(_partition(rest, rng) if len(rest) >= 3
                           else {s: "train" for s in rest})
    df["split"] = df["speaker"].map(mapping)
    return df


def cv_folds(df: pd.DataFrame, k: int = 5, seed: int = SEED):
    speakers = np.array(sorted(df["speaker"].unique()))
    np.random.default_rng(seed).shuffle(speakers)
    order = {s: i for i, s in enumerate(speakers)}
    groups = df["speaker"].map(order).to_numpy()
    k = min(k, len(speakers))
    return list(GroupKFold(n_splits=k).split(np.zeros(len(df)), groups=groups))
```

- [ ] **Step 3: Implement `ser/data/manifest.py`**

```python
import pandas as pd

from ser.config import DATA_DIR, EXTRA_LABELS, LABELS
from ser.data.corpora import CORPORA
from ser.data.splits import assign_splits

MANIFEST = DATA_DIR / "manifest.csv"


def build_manifest() -> pd.DataFrame:
    rows = []
    for name, corpus in CORPORA.items():
        root = DATA_DIR / "raw" / name
        if not root.exists():
            print(f"skip {name}: not downloaded")
            continue
        for u in corpus.parse(root):
            rows.append(dict(
                utt_id=f"{name}_{u.path.stem}", path=str(u.path), corpus=name,
                language=corpus.language, speaker=f"{name}:{u.speaker}", sex=u.sex, label=u.label,
                speaker_independent=corpus.speaker_independent,
            ))
    df = assign_splits(pd.DataFrame(rows))
    assert df["utt_id"].is_unique, "utt_id collision"
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(MANIFEST, index=False)
    return df


def load_manifest() -> pd.DataFrame:
    return pd.read_csv(MANIFEST)


def select(df: pd.DataFrame, language: str) -> pd.DataFrame:
    if language == "multi":
        return df[df["label"].isin(LABELS)].reset_index(drop=True)
    part = df[df["language"] == language]
    keep_extra = part["corpus"].nunique() == 1
    allowed = LABELS + (EXTRA_LABELS if keep_extra else [])
    return part[part["label"].isin(allowed)].reset_index(drop=True)


def classes_for(df: pd.DataFrame) -> list[str]:
    present = set(df["label"])
    return [l for l in LABELS + EXTRA_LABELS if l in present]


if __name__ == "__main__":
    out = build_manifest()
    print(out.groupby(["language", "corpus", "split"]).size().unstack(fill_value=0))
    print(out.groupby(["language", "label"]).size().unstack(fill_value=0))
```

- [ ] **Step 4: Run** `pytest tests/data -v` — Expected: all pass.

- [ ] **Step 5: Build the real manifest and check it by eye**

Run: `python -m ser.data.manifest`
Expected: a table with every downloaded corpus having non-zero train/val/test counts, and a language × label table. Paste both tables into `docs/datasets.md` under a "Manifest" heading.

- [ ] **Step 6: Commit** — `git add ser tests docs && git commit -m "feat: manifest and speaker-independent splits"`

---

### Task 7: Feature cache

**Files:**
- Create: `ser/data/cache.py`, `tests/data/test_cache.py`

**Interfaces:**
- Consumes: `load_audio`, `log_mel`, `feature_vector`, `f0_contour`, `glottal_flow`, `load_manifest`.
- Produces:
  - `cache_one(utt_id: str, path: str) -> bool` — writes `data/cache/mel/<utt_id>.npy` (float16 `(64, 301)`) and `data/cache/feat/<utt_id>.npy` (float32 `(73,)`); returns False and writes nothing if the audio cannot be read or is too short.
  - `build_cache(df, n_jobs=-1) -> list[str]` — returns the utt_ids that failed; skips files already cached.
  - CLI `python -m ser.data.cache` — builds the cache, then rewrites `data/manifest.csv` without the failed rows.

- [ ] **Step 1: Write the failing test** — `tests/data/test_cache.py`

```python
import numpy as np
import soundfile as sf

from ser.data import cache


def test_cache_one_writes_both_arrays(tmp_path, monkeypatch, vowel):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    wav = tmp_path / "v.wav"
    sf.write(wav, vowel[0], 16000)
    assert cache.cache_one("u1", str(wav))
    assert np.load(tmp_path / "mel" / "u1.npy").shape == (64, 301)
    assert np.load(tmp_path / "feat" / "u1.npy").shape == (73,)


def test_cache_one_reports_bad_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not audio")
    assert cache.cache_one("u2", str(bad)) is False
    assert not (tmp_path / "mel" / "u2.npy").exists()
```

Run: `pytest tests/data/test_cache.py -v` — Expected: FAIL on import.

- [ ] **Step 2: Implement `ser/data/cache.py`**

```python
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from ser.config import CACHE_DIR
from ser.features import f0_contour, feature_vector, glottal_flow, load_audio, log_mel


def cache_one(utt_id: str, path: str) -> bool:
    mel_path = CACHE_DIR / "mel" / f"{utt_id}.npy"
    feat_path = CACHE_DIR / "feat" / f"{utt_id}.npy"
    if mel_path.exists() and feat_path.exists():
        return True
    try:
        y = load_audio(path)
    except Exception:
        return False
    f0, voiced = f0_contour(y)
    vec = feature_vector(y, f0=f0, voiced=voiced, flow=glottal_flow(y))
    mel_path.parent.mkdir(parents=True, exist_ok=True)
    feat_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mel_path, log_mel(y).astype(np.float16))
    np.save(feat_path, vec)
    return True


def build_cache(df, n_jobs: int = -1) -> list[str]:
    ok = Parallel(n_jobs=n_jobs)(
        delayed(cache_one)(u, p) for u, p in tqdm(list(zip(df["utt_id"], df["path"])))
    )
    return [u for u, good in zip(df["utt_id"], ok) if not good]


if __name__ == "__main__":
    from ser.data.manifest import MANIFEST, load_manifest

    manifest = load_manifest()
    failed = build_cache(manifest)
    print(f"cached {len(manifest) - len(failed)}, failed {len(failed)}: {failed[:10]}")
    if failed:
        manifest[~manifest["utt_id"].isin(failed)].to_csv(MANIFEST, index=False)
```

- [ ] **Step 3: Run** `pytest tests/data/test_cache.py -v` — Expected: 2 passed.

- [ ] **Step 4: Build the real cache**

Run: `python -m ser.data.cache` (pYIN dominates; expect tens of minutes across all cores).
Expected: `failed` is zero or a handful. If more than 1 % fail, stop and inspect the first failing file with `load_audio` before going on.

- [ ] **Step 5: Commit** — `git add ser tests && git commit -m "feat: on-disk feature cache"`

---

### Task 8: Model architectures

**Files:**
- Create: `ser/models/__init__.py`, `ser/models/scratch_cnn.py`, `ser/models/resnet_ft.py`, `ser/models/dilated_cnn.py`, `ser/models/mlp.py`, `tests/test_models.py`

**Interfaces:**
- Produces:
  - `ARCHS = ["scratch_cnn", "resnet_ft", "dilated_cnn", "mlp", "mlp_ovr"]`
  - `INPUT_KIND: dict[str, str]` — `"mel"` for the three CNNs, `"feat"` for `mlp` and `mlp_ovr`.
  - `build_model(arch: str, n_classes: int, n_features: int = 73) -> nn.Module`
  - CNN `forward(x)`: `x` is `(B, 1, 64, T)` → logits `(B, n_classes)`.
  - MLP `forward(x)`: `x` is `(B, 73)` → logits `(B, n_classes)`. `mlp_ovr` has the same signature but is one separate binary MLP per emotion (no shared weights), trained with `BCEWithLogitsLoss`; its logits are concatenated.
  - `count_trainable(model) -> int`

Dilated design: six 3×3 conv blocks with time-axis dilation 1, 2, 4, 8, 16, 32 and no pooling along time, so the receptive field spans ~1.3 s at 10 ms hop while frame resolution is preserved; frequency is halved by stride in blocks 2, 4 and 6. Neither inspiration paper uses dilated convolutions (see `docs/papers.md`), so this schedule is the project's own design — the standard exponential schedule from WaveNet/TCN work — and the presentation must present it as such, not as a reproduction.

- [ ] **Step 1: Write the failing tests** — `tests/test_models.py`

```python
import pytest
import torch

from ser.models import ARCHS, INPUT_KIND, build_model, count_trainable


@pytest.mark.parametrize("arch", ARCHS)
def test_forward_shape(arch):
    model = build_model(arch, n_classes=7).eval()
    x = torch.randn(2, 1, 64, 301) if INPUT_KIND[arch] == "mel" else torch.randn(2, 73)
    with torch.no_grad():
        assert model(x).shape == (2, 7)


def test_cnns_accept_variable_length():
    for arch in ("scratch_cnn", "dilated_cnn", "resnet_ft"):
        model = build_model(arch, n_classes=6).eval()
        with torch.no_grad():
            assert model(torch.randn(1, 1, 64, 180)).shape == (1, 6)


def test_resnet_backbone_is_frozen():
    model = build_model("resnet_ft", n_classes=7)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("head.") for n in trainable)
    assert count_trainable(model) < 200_000


def test_resnet_backbone_stays_in_eval_mode():
    model = build_model("resnet_ft", n_classes=7).train()
    assert not model.backbone.training and model.head.training


def test_dilated_cnn_preserves_time_resolution():
    model = build_model("dilated_cnn", n_classes=7)
    feats = model.features(torch.randn(1, 1, 64, 301))
    assert feats.shape[-1] == 301


def test_small_models_are_small():
    assert count_trainable(build_model("scratch_cnn", 7)) < 1_500_000
    assert count_trainable(build_model("dilated_cnn", 7)) < 1_500_000
```

Run: `pytest tests/test_models.py -v` — Expected: FAIL on import.

- [ ] **Step 2: Implement `ser/models/scratch_cnn.py`**

```python
from torch import nn


def _block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ScratchCNN(nn.Module):
    def __init__(self, n_classes: int, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            _block(1, width), _block(width, width * 2),
            _block(width * 2, width * 4), _block(width * 4, width * 8),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(width * 8, n_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))
```

- [ ] **Step 3: Implement `ser/models/resnet_ft.py`**

```python
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ResNetFT(nn.Module):
    """ImageNet ResNet-18, frozen; only the fully connected head is trained."""

    def __init__(self, n_classes: int, dropout: float = 0.4, pretrained: bool = True):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Identity()
        for p in net.parameters():
            p.requires_grad = False
        self.backbone = net.eval()
        self.head = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(256, n_classes)
        )
        self.register_buffer("mean", _MEAN)
        self.register_buffer("std", _STD)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()            # keep BatchNorm statistics frozen
        return self

    def forward(self, x):
        # standardised mel (~N(0,1)) -> roughly [0,1] image range -> ImageNet normalisation
        img = (x.clamp(-3, 3) / 6 + 0.5).expand(-1, 3, -1, -1)
        with torch.no_grad():
            z = self.backbone((img - self.mean) / self.std)
        return self.head(z)
```

- [ ] **Step 4: Implement `ser/models/dilated_cnn.py`**

```python
from torch import nn


def _dilated(c_in, c_out, dilation, halve_freq):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=(2 if halve_freq else 1, 1),
                  padding=(1, dilation), dilation=(1, dilation), bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class DilatedCNN(nn.Module):
    """Time-dilated CNN: dilation 1,2,4,8,16,32 along time, no temporal pooling."""

    def __init__(self, n_classes: int, width: int = 48, dropout: float = 0.3):
        super().__init__()
        chans = [1, width, width, width * 2, width * 2, width * 4, width * 4]
        self.features = nn.Sequential(*[
            _dilated(chans[i], chans[i + 1], 2 ** i, halve_freq=i % 2 == 1) for i in range(6)
        ])
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(width * 4, n_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))
```

- [ ] **Step 5: Implement `ser/models/mlp.py`**

```python
from torch import nn


class MLP(nn.Module):
    def __init__(self, n_features: int, n_classes: int, hidden=(256, 128, 64), dropout: float = 0.3):
        super().__init__()
        layers, d = [], n_features
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, n_classes))

    def forward(self, x):
        return self.net(x)


class OneVsRestMLP(nn.Module):
    """One independent binary MLP per emotion; logits concatenated to (B, n_classes)."""

    def __init__(self, n_features: int, n_classes: int):
        super().__init__()
        self.detectors = nn.ModuleList(
            MLP(n_features, 1, hidden=(128, 64)) for _ in range(n_classes)
        )

    def forward(self, x):
        return torch.cat([d(x) for d in self.detectors], dim=1)
```

(`ser/models/mlp.py` starts with `import torch` and `from torch import nn`.)

- [ ] **Step 6: Implement `ser/models/__init__.py`**

```python
from ser.models.dilated_cnn import DilatedCNN
from ser.models.mlp import MLP, OneVsRestMLP
from ser.models.resnet_ft import ResNetFT
from ser.models.scratch_cnn import ScratchCNN

ARCHS = ["scratch_cnn", "resnet_ft", "dilated_cnn", "mlp", "mlp_ovr"]
INPUT_KIND = {"scratch_cnn": "mel", "resnet_ft": "mel", "dilated_cnn": "mel",
              "mlp": "feat", "mlp_ovr": "feat"}


def build_model(arch: str, n_classes: int, n_features: int = 73):
    if arch == "scratch_cnn":
        return ScratchCNN(n_classes)
    if arch == "resnet_ft":
        return ResNetFT(n_classes)
    if arch == "dilated_cnn":
        return DilatedCNN(n_classes)
    if arch == "mlp":
        return MLP(n_features, n_classes)
    if arch == "mlp_ovr":
        return OneVsRestMLP(n_features, n_classes)
    raise KeyError(arch)


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
```

- [ ] **Step 7: Run** `pytest tests/test_models.py -v` — Expected: all pass (first run downloads ResNet-18 weights, ~45 MB).

- [ ] **Step 8: Commit** — `git add ser tests && git commit -m "feat: scratch, fine-tuned, dilated CNN and MLP architectures"`

---

### Task 9: Training loop

**Files:**
- Create: `ser/torch_data.py`, `ser/train.py`, `tests/test_train_smoke.py`

**Interfaces:**
- Consumes: `build_model`, `INPUT_KIND`, `select`, `classes_for`, `cv_folds`, `SMALL_SPEAKER_THRESHOLD`, cache files.
- Produces:
  - `MelDataset(df, classes, augment: bool)` → `(tensor (1,64,301), int)`; `FeatDataset(df, classes, mean, std)` → `(tensor (73,), int)`.
  - `fit(arch, train_df, val_df, classes, epochs, device="cpu") -> tuple[nn.Module, dict, dict]` — `(model, history, scaler)`; `history = {"epoch": [], "train_loss": [], "val_loss": [], "val_uar": []}`; `scaler = {"mean": [...], "std": [...]}` for feature models, `{}` for CNNs. Restores the best-validation-UAR weights.
  - `predict(model, arch, df, classes, scaler) -> tuple[np.ndarray, np.ndarray]` — `(y_true, probs)`; softmax for multi-class, sigmoid normalised to sum 1 for `mlp_ovr`.
  - `train_run(arch, language, epochs=None) -> Path` — writes `runs/<arch>_<language>/{model.pt, card.json, history.json, test_predictions.npz}`. `card.json` = `{id, arch, language, classes, input_kind, scaler, protocol, n_train, n_val, n_test, train_seconds, speaker_independent}` (`speaker_independent` is false when any corpus in the run lacks speaker ids — MESD); `protocol ∈ {"holdout", "cv5"}`. `test_predictions.npz` holds `y_true`, `probs` — for `cv5`, the concatenated out-of-fold predictions; the saved `model.pt` is always the train-split model.
  - CLI: `python -m ser.train --arch scratch_cnn --language de [--epochs N]`
  - `DEFAULT_EPOCHS = {"scratch_cnn": 40, "dilated_cnn": 40, "resnet_ft": 15, "mlp": 80, "mlp_ovr": 80}`, early-stopping patience 8.

- [ ] **Step 1: Write the failing smoke test** — `tests/test_train_smoke.py`

```python
import json

import numpy as np
import pandas as pd
import pytest

from ser import config, train
from ser.models import ARCHS


@pytest.fixture
def tiny_world(tmp_path, monkeypatch):
    """24 fake utterances, 6 speakers, 3 classes, with random cached features."""
    rng = np.random.default_rng(0)
    rows = []
    for s in range(6):
        for i, label in enumerate(["anger", "sadness", "neutral"] * 2):
            uid = f"fake_{s}_{i}"
            rows.append(dict(utt_id=uid, path="x", corpus="fake", language="de",
                             speaker=f"fake:{s}", sex="f", label=label,
                             split=["train", "train", "train", "train", "val", "test"][s]))
            for kind, shape, dt in (("mel", (64, 301), np.float16), ("feat", (73,), np.float32)):
                p = tmp_path / "cache" / kind
                p.mkdir(parents=True, exist_ok=True)
                np.save(p / f"{uid}.npy", rng.standard_normal(shape).astype(dt))
    df = pd.DataFrame(rows)
    monkeypatch.setattr(train, "CACHE_DIR", tmp_path / "cache", raising=False)
    monkeypatch.setattr("ser.torch_data.CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(train, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(train, "load_manifest", lambda: df)
    return tmp_path


@pytest.mark.parametrize("arch", ARCHS)
def test_one_epoch_run_writes_artifacts(arch, tiny_world):
    out = train.train_run(arch, "de", epochs=1)
    card = json.loads((out / "card.json").read_text())
    assert card["classes"] == ["anger", "sadness", "neutral"]
    assert card["protocol"] == "cv5"            # 6 speakers <= threshold
    assert (out / "model.pt").exists()
    preds = np.load(out / "test_predictions.npz")
    assert preds["probs"].shape == (len(preds["y_true"]), 3)
    assert np.allclose(preds["probs"].sum(1), 1, atol=1e-4)
    assert (arch in ("mlp", "mlp_ovr")) == bool(card["scaler"])
```

Run: `pytest tests/test_train_smoke.py -v` — Expected: FAIL on import.

- [ ] **Step 2: Implement `ser/torch_data.py`**

```python
import numpy as np
import torch
from torch.utils.data import Dataset

from ser.config import CACHE_DIR


def spec_augment(mel: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Two frequency masks (<=8 bands), two time masks (<=30 frames), circular time shift."""
    mel = torch.roll(mel, int(rng.integers(-30, 31)), dims=-1)
    _, n_mels, n_frames = mel.shape
    for _ in range(2):
        f = int(rng.integers(0, 9)); f0 = int(rng.integers(0, n_mels - f + 1))
        mel[:, f0:f0 + f, :] = 0
        t = int(rng.integers(0, 31)); t0 = int(rng.integers(0, n_frames - t + 1))
        mel[:, :, t0:t0 + t] = 0
    return mel


class MelDataset(Dataset):
    def __init__(self, df, classes, augment=False, seed=0):
        self.ids = list(df["utt_id"])
        self.y = [classes.index(l) for l in df["label"]]
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        mel = np.load(CACHE_DIR / "mel" / f"{self.ids[i]}.npy").astype(np.float32)
        x = torch.from_numpy(mel).unsqueeze(0)
        return (spec_augment(x, self.rng) if self.augment else x), self.y[i]


class FeatDataset(Dataset):
    def __init__(self, df, classes, mean, std):
        feats = np.stack([np.load(CACHE_DIR / "feat" / f"{u}.npy") for u in df["utt_id"]])
        self.x = torch.from_numpy(((feats - mean) / std).astype(np.float32))
        self.y = [classes.index(l) for l in df["label"]]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def feature_scaler(df):
    feats = np.stack([np.load(CACHE_DIR / "feat" / f"{u}.npy") for u in df["utt_id"]])
    return feats.mean(0), feats.std(0) + 1e-6
```

- [ ] **Step 3: Implement `ser/train.py`**

```python
import argparse
import copy
import json
import time

import numpy as np
import torch
from sklearn.metrics import recall_score
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from ser.config import RUNS_DIR, SEED
from ser.data.manifest import classes_for, load_manifest, select
from ser.data.splits import SMALL_SPEAKER_THRESHOLD, cv_folds
from ser.models import ARCHS, INPUT_KIND, build_model
from ser.torch_data import FeatDataset, MelDataset, feature_scaler

DEFAULT_EPOCHS = {"scratch_cnn": 40, "dilated_cnn": 40, "resnet_ft": 15, "mlp": 80, "mlp_ovr": 80}
PATIENCE = 8


def _dataset(arch, df, classes, scaler, augment):
    if INPUT_KIND[arch] == "mel":
        return MelDataset(df, classes, augment=augment, seed=SEED)
    return FeatDataset(df, classes, np.asarray(scaler["mean"]), np.asarray(scaler["std"]))


def _loss_fn(arch, train_labels, n_classes):
    counts = np.bincount(train_labels, minlength=n_classes).astype(np.float32)
    weights = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)))
    if arch == "mlp_ovr":
        pos = torch.tensor((counts.sum() - counts) / np.maximum(counts, 1))
        bce = nn.BCEWithLogitsLoss(pos_weight=pos)
        return lambda logits, y: bce(logits, nn.functional.one_hot(y, n_classes).float())
    return nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)


def _probs(arch, logits):
    if arch == "mlp_ovr":
        p = torch.sigmoid(logits)
        return p / p.sum(1, keepdim=True)
    return torch.softmax(logits, 1)


def predict(model, arch, df, classes, scaler):
    loader = DataLoader(_dataset(arch, df, classes, scaler, augment=False), batch_size=64)
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(_probs(arch, model(x)).numpy())
            ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)


def fit(arch, train_df, val_df, classes, epochs, device="cpu"):
    torch.manual_seed(SEED)
    scaler = {}
    if INPUT_KIND[arch] == "feat":
        mean, std = feature_scaler(train_df)
        scaler = {"mean": mean.tolist(), "std": std.tolist()}
    train_ds = _dataset(arch, train_df, classes, scaler, augment=True)

    # balance languages in the pooled model; a no-op for single-language runs
    lang_freq = train_df["language"].map(train_df["language"].value_counts()).to_numpy()
    sampler = WeightedRandomSampler(1.0 / lang_freq, num_samples=len(train_ds), replacement=True,
                                    generator=torch.Generator().manual_seed(SEED))
    loader = DataLoader(train_ds, batch_size=32, sampler=sampler, drop_last=len(train_ds) > 32)

    model = build_model(arch, len(classes)).to(device)
    loss_fn = _loss_fn(arch, np.asarray(train_ds.y), len(classes))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_uar": []}
    best_uar, best_state, stale = -1.0, copy.deepcopy(model.state_dict()), 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y); n += len(y)
        sched.step()

        y_true, probs = predict(model, arch, val_df, classes, scaler)
        val_loss = float(-np.log(probs[np.arange(len(y_true)), y_true] + 1e-9).mean())
        uar = float(recall_score(y_true, probs.argmax(1), average="macro", zero_division=0))
        for k, v in zip(history, (epoch, total / max(n, 1), val_loss, uar)):
            history[k].append(v)
        print(f"  epoch {epoch:3d}  train {total / max(n, 1):.3f}  val {val_loss:.3f}  UAR {uar:.3f}")

        if uar > best_uar:
            best_uar, best_state, stale = uar, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, history, scaler


def train_run(arch: str, language: str, epochs: int | None = None):
    epochs = epochs or DEFAULT_EPOCHS[arch]
    df = select(load_manifest(), language)
    classes = classes_for(df)
    train_df, val_df, test_df = (df[df["split"] == s].reset_index(drop=True)
                                 for s in ("train", "val", "test"))
    out = RUNS_DIR / f"{arch}_{language}"
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()

    print(f"[{arch} / {language}] deployment model: {len(train_df)} train, {len(val_df)} val")
    model, history, scaler = fit(arch, train_df, val_df, classes, epochs)

    if df["speaker"].nunique() <= SMALL_SPEAKER_THRESHOLD:
        protocol, ys, ps = "cv5", [], []
        for k, (tr, te) in enumerate(cv_folds(df, k=5)):
            print(f"[{arch} / {language}] CV fold {k + 1}")
            fold_train = df.iloc[tr]
            val_speakers = sorted(fold_train["speaker"].unique())[:1]
            fold_val = fold_train[fold_train["speaker"].isin(val_speakers)]
            fold_fit = fold_train[~fold_train["speaker"].isin(val_speakers)]
            m, _, sc = fit(arch, fold_fit.reset_index(drop=True), fold_val.reset_index(drop=True),
                           classes, epochs)
            y, p = predict(m, arch, df.iloc[te].reset_index(drop=True), classes, sc)
            ys.append(y); ps.append(p)
        y_true, probs = np.concatenate(ys), np.concatenate(ps)
    else:
        protocol = "holdout"
        y_true, probs = predict(model, arch, test_df, classes, scaler)

    torch.save(model.state_dict(), out / "model.pt")
    np.savez(out / "test_predictions.npz", y_true=y_true, probs=probs)
    (out / "history.json").write_text(json.dumps(history))
    (out / "card.json").write_text(json.dumps(dict(
        id=f"{arch}_{language}", arch=arch, language=language, classes=classes,
        input_kind=INPUT_KIND[arch], scaler=scaler, protocol=protocol,
        n_train=len(train_df), n_val=len(val_df), n_test=int(len(y_true)),
        train_seconds=round(time.time() - start, 1),
        speaker_independent=bool(df["speaker_independent"].all()) if "speaker_independent" in df else True,
    ), indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=ARCHS)
    ap.add_argument("--language", required=True)
    ap.add_argument("--epochs", type=int)
    args = ap.parse_args()
    print(train_run(args.arch, args.language, args.epochs))
```

- [ ] **Step 4: Run** `pytest tests/test_train_smoke.py -v` — Expected: 5 passed.

- [ ] **Step 5: Sanity-check learning on real data**

Run: `python -m ser.train --arch mlp --language de`
Expected: validation UAR climbs well above chance (chance ≈ 0.14 for 7 classes) within 20 epochs; published EmoDB speaker-independent MLP baselines sit around 0.6–0.75. If it stays at chance, the bug is in label mapping or the scaler — check `card.json` classes against the manifest before touching hyper-parameters.

- [ ] **Step 6: Commit** — `git add ser tests && git commit -m "feat: training loop with holdout and leave-speakers-out CV"`

---

### Task 10: Evaluation and stats JSON

**Files:**
- Create: `ser/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `runs/<id>/{card.json, history.json, test_predictions.npz, model.pt}`, `predict`, `build_model`.
- Produces:
  - `run_stats(run_dir: Path) -> dict` — the per-run JSON:
    ```
    {id, arch, language, classes, protocol, speaker_independent, n_train, n_test, train_seconds,
     metrics: {accuracy, uar, macro_f1},
     per_class: [{label, precision, recall, f1, support}],
     confusion: int[C][C]            # rows = true, columns = predicted
     params, size_mb, latency_ms, history}
    ```
  - `cross_lingual(arch: str) -> dict` — `{languages: [...], uar: float[L][L]}`; row = training language, column = test language, evaluated on the column language's test split restricted to classes the row model knows; `null` where no class overlaps.
  - CLI `python -m ser.evaluate` — writes `web/public/stats/<id>.json` for every run and `web/public/stats/index.json` = `{generated, labels, runs: [{id, arch, language, protocol, speaker_independent, accuracy, uar, macro_f1, params, size_mb, latency_ms}], cross_lingual: {<arch>: {...}}}`.

- [ ] **Step 1: Write the failing test** — `tests/test_evaluate.py`

```python
import json

import numpy as np
import torch

from ser import evaluate
from ser.models import build_model


def _fake_run(tmp_path, arch="mlp"):
    run = tmp_path / f"{arch}_de"
    run.mkdir()
    classes = ["anger", "sadness", "neutral"]
    y = np.array([0, 0, 1, 1, 2, 2])
    probs = np.eye(3)[[0, 1, 1, 1, 2, 0]] * 0.8 + 0.2 / 3
    np.savez(run / "test_predictions.npz", y_true=y, probs=probs)
    (run / "history.json").write_text(json.dumps({"epoch": [1], "train_loss": [1.0], "val_loss": [1.0], "val_uar": [0.5]}))
    (run / "card.json").write_text(json.dumps(dict(
        id=f"{arch}_de", arch=arch, language="de", classes=classes, input_kind="feat",
        scaler={"mean": [0] * 73, "std": [1] * 73}, protocol="holdout",
        n_train=10, n_val=2, n_test=6, train_seconds=1.0)))
    torch.save(build_model(arch, 3).state_dict(), run / "model.pt")
    return run


def test_run_stats_metrics(tmp_path):
    s = evaluate.run_stats(_fake_run(tmp_path))
    assert s["metrics"]["accuracy"] == 4 / 6
    assert s["confusion"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert abs(s["metrics"]["uar"] - (0.5 + 1.0 + 0.5) / 3) < 1e-9
    assert [c["label"] for c in s["per_class"]] == ["anger", "sadness", "neutral"]
    assert s["params"] > 0 and s["latency_ms"] > 0 and s["size_mb"] > 0
    json.dumps(s)                       # must be JSON-serialisable
```

Run: `pytest tests/test_evaluate.py -v` — Expected: FAIL on import.

- [ ] **Step 2: Implement `ser/evaluate.py`**

```python
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support, recall_score

from ser.config import LABELS, LANGUAGES, RUNS_DIR, STATS_DIR
from ser.models import ARCHS, INPUT_KIND, build_model


def load_run(run_dir: Path):
    card = json.loads((run_dir / "card.json").read_text())
    model = build_model(card["arch"], len(card["classes"]))
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
    return model.eval(), card


def _latency_ms(model, arch, repeats=20):
    x = torch.randn(1, 1, 64, 301) if INPUT_KIND[arch] == "mel" else torch.randn(1, 73)
    with torch.no_grad():
        for _ in range(3):
            model(x)
        start = time.perf_counter()
        for _ in range(repeats):
            model(x)
    return round((time.perf_counter() - start) / repeats * 1000, 2)


def run_stats(run_dir: Path) -> dict:
    model, card = load_run(run_dir)
    preds = np.load(run_dir / "test_predictions.npz")
    y, yhat = preds["y_true"], preds["probs"].argmax(1)
    idx = list(range(len(card["classes"])))
    p, r, f, sup = precision_recall_fscore_support(y, yhat, labels=idx, zero_division=0)
    return dict(
        id=card["id"], arch=card["arch"], language=card["language"], classes=card["classes"],
        protocol=card["protocol"], n_train=card["n_train"], n_test=card["n_test"],
        train_seconds=card["train_seconds"],
        speaker_independent=card.get("speaker_independent", True),
        metrics=dict(
            accuracy=float(accuracy_score(y, yhat)),
            uar=float(recall_score(y, yhat, labels=idx, average="macro", zero_division=0)),
            macro_f1=float(f1_score(y, yhat, labels=idx, average="macro", zero_division=0)),
        ),
        per_class=[dict(label=c, precision=float(p[i]), recall=float(r[i]), f1=float(f[i]), support=int(sup[i]))
                   for i, c in enumerate(card["classes"])],
        confusion=confusion_matrix(y, yhat, labels=idx).tolist(),
        params=int(sum(t.numel() for t in model.parameters())),
        size_mb=round((run_dir / "model.pt").stat().st_size / 1e6, 2),
        latency_ms=_latency_ms(model, card["arch"]),
        history=json.loads((run_dir / "history.json").read_text()),
    )


def cross_lingual(arch: str) -> dict:
    from ser.data.manifest import load_manifest
    from ser.train import predict

    manifest = load_manifest()
    langs = [l for l in LANGUAGES if (RUNS_DIR / f"{arch}_{l}").exists()]
    matrix = []
    for src in langs:
        model, card = load_run(RUNS_DIR / f"{arch}_{src}")
        row = []
        for tgt in langs:
            test = manifest[(manifest["language"] == tgt) & (manifest["split"] == "test")
                            & manifest["label"].isin(card["classes"])].reset_index(drop=True)
            if test.empty:
                row.append(None)
                continue
            y, probs = predict(model, arch, test, card["classes"], card["scaler"])
            present = sorted(set(y))
            row.append(float(recall_score(y, probs.argmax(1), labels=present, average="macro", zero_division=0)))
        matrix.append(row)
    return dict(languages=langs, uar=matrix)


if __name__ == "__main__":
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    runs = []
    for run_dir in sorted(p for p in RUNS_DIR.iterdir() if (p / "card.json").exists()):
        s = run_stats(run_dir)
        (STATS_DIR / f"{s['id']}.json").write_text(json.dumps(s))
        runs.append({k: s[k] for k in ("id", "arch", "language", "protocol", "speaker_independent", "params", "size_mb", "latency_ms")}
                    | s["metrics"])
        print(f"{s['id']:28s} acc {s['metrics']['accuracy']:.3f}  UAR {s['metrics']['uar']:.3f}")
    index = dict(generated=datetime.now(timezone.utc).isoformat(), labels=LABELS, runs=runs,
                 cross_lingual={a: cross_lingual(a) for a in ARCHS})
    (STATS_DIR / "index.json").write_text(json.dumps(index))
```

Note on the diagonal of the cross-lingual matrix: for a `cv5` language the diagonal entry is the train-split model scored on its own held-out test speakers, which can differ slightly from the headline CV figure. The web app labels it as such (Plan 2).

- [ ] **Step 3: Run** `pytest tests/test_evaluate.py -v` — Expected: 1 passed.

- [ ] **Step 4: Commit** — `git add ser tests && git commit -m "feat: evaluation metrics and stats JSON for the web app"`

---

### Task 11: Fusion CNN (spectrogram + handcrafted features)

**Files:**
- Create: `ser/models/fusion_cnn.py`, `tests/test_fusion.py`
- Modify: `ser/models/__init__.py`, `ser/torch_data.py`, `ser/train.py`, `ser/evaluate.py`

**Interfaces:**
- Consumes: `ScratchCNN.features`, `MelDataset`, `feature_scaler`, `fit`, `predict`.
- Produces:
  - `FusionCNN(n_classes, n_features=73)`; `forward(x)` where `x` is a pair `(mel (B,1,64,T), feat (B,73))` → logits `(B, n_classes)`.
  - `ARCHS` gains `"fusion_cnn"`; `INPUT_KIND["fusion_cnn"] = "both"`.
  - `FusionDataset(df, classes, mean, std, augment)` → `((mel, feat), int)`. PyTorch's default collate turns this into `[mel_batch, feat_batch]`, which `forward` unpacks — so `fit` and `predict` keep calling `model(x)` unchanged.
  - `card.json` `scaler` is populated for every arch whose `INPUT_KIND` is not `"mel"`.

This follows Mengist et al. (Sci. Rep. 2026): a 2-D CNN branch on the spectrogram and a second branch on handcrafted "local" features, concatenated → Dense(128) → Dropout(0.4) → softmax. One deliberate difference, recorded in the module docstring: their second branch is a 1-D CNN over a frame-level feature sequence; ours are utterance-level statistics (a 73-vector with no time axis), so the second branch is fully connected.

- [ ] **Step 1: Write the failing tests** — `tests/test_fusion.py`

```python
import json

import numpy as np
import torch

from ser.models import INPUT_KIND, build_model, count_trainable


def test_fusion_forward_and_kind():
    assert INPUT_KIND["fusion_cnn"] == "both"
    model = build_model("fusion_cnn", n_classes=7).eval()
    with torch.no_grad():
        out = model([torch.randn(2, 1, 64, 301), torch.randn(2, 73)])
    assert out.shape == (2, 7)
    assert count_trainable(model) < 2_000_000


def test_fusion_uses_both_branches():
    model = build_model("fusion_cnn", n_classes=4).eval()
    mel, feat = torch.randn(1, 1, 64, 301), torch.randn(1, 73)
    with torch.no_grad():
        base = model([mel, feat])
        assert not torch.allclose(base, model([mel, feat + 1.0]))
        assert not torch.allclose(base, model([mel + 1.0, feat]))


def test_fusion_trains_and_saves_scaler(tiny_world):
    from ser import train
    out = train.train_run("fusion_cnn", "de", epochs=1)
    card = json.loads((out / "card.json").read_text())
    assert card["input_kind"] == "both" and len(card["scaler"]["mean"]) == 73
    probs = np.load(out / "test_predictions.npz")["probs"]
    assert np.allclose(probs.sum(1), 1, atol=1e-4)
```

Move the `tiny_world` fixture from `tests/test_train_smoke.py` into `tests/conftest.py` (unchanged) so both test files share it.

Run: `pytest tests/test_fusion.py -v` — Expected: FAIL, `KeyError: 'fusion_cnn'`.

- [ ] **Step 2: Implement `ser/models/fusion_cnn.py`**

```python
import torch
from torch import nn

from ser.models.scratch_cnn import ScratchCNN


class FusionCNN(nn.Module):
    """Two-branch network after Mengist et al. (Sci. Rep. 2026).

    Branch 1: 2-D CNN on the log-mel spectrogram. Branch 2: handcrafted features.
    Their branch 2 is a 1-D CNN over frame-level features; ours are utterance-level
    statistics with no time axis, so branch 2 is fully connected.
    Fusion head as in the paper: concat -> Dense(128) -> Dropout(0.4) -> classes.
    """

    def __init__(self, n_classes: int, n_features: int = 73, width: int = 32):
        super().__init__()
        self.spec = nn.Sequential(ScratchCNN(n_classes, width).features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.local = nn.Sequential(
            nn.Linear(n_features, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(width * 8 + 64, 128), nn.ReLU(inplace=True), nn.Dropout(0.4), nn.Linear(128, n_classes)
        )

    def forward(self, x):
        mel, feat = x
        return self.head(torch.cat([self.spec(mel), self.local(feat)], dim=1))
```

- [ ] **Step 3: Register it** — in `ser/models/__init__.py`: import `FusionCNN`; append `"fusion_cnn"` to `ARCHS`; add `"fusion_cnn": "both"` to `INPUT_KIND`; in `build_model` add before the `raise`:

```python
    if arch == "fusion_cnn":
        return FusionCNN(n_classes, n_features)
```

- [ ] **Step 4: Dataset** — append to `ser/torch_data.py`:

```python
class FusionDataset(Dataset):
    def __init__(self, df, classes, mean, std, augment=False, seed=0):
        self.mel = MelDataset(df, classes, augment=augment, seed=seed)
        self.feat = FeatDataset(df, classes, mean, std)
        self.y = self.mel.y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (self.mel[i][0], self.feat[i][0]), self.y[i]
```

- [ ] **Step 5: Training** — in `ser/train.py`:
  - import `FusionDataset`; add `"fusion_cnn": 40` to `DEFAULT_EPOCHS`.
  - Replace `_dataset` with:

```python
def _dataset(arch, df, classes, scaler, augment):
    kind = INPUT_KIND[arch]
    if kind == "mel":
        return MelDataset(df, classes, augment=augment, seed=SEED)
    mean, std = np.asarray(scaler["mean"]), np.asarray(scaler["std"])
    if kind == "both":
        return FusionDataset(df, classes, mean, std, augment=augment, seed=SEED)
    return FeatDataset(df, classes, mean, std)
```

  - In `fit`, change the scaler condition from `INPUT_KIND[arch] == "feat"` to `INPUT_KIND[arch] != "mel"`.
  - In `tests/test_train_smoke.py`, change the last assertion to `assert (INPUT_KIND[arch] != "mel") == bool(card["scaler"])` and import `INPUT_KIND`.

- [ ] **Step 6: Latency** — in `ser/evaluate.py` `_latency_ms`, replace the `x = …` line with:

```python
    kind = INPUT_KIND[arch]
    mel, feat = torch.randn(1, 1, 64, 301), torch.randn(1, 73)
    x = mel if kind == "mel" else feat if kind == "feat" else [mel, feat]
```

- [ ] **Step 7: Run** `pytest tests -v` — Expected: everything passes, including the now 6-arch parametrised smoke test. `tests/test_models.py::test_forward_shape` needs the same three-way input choice as Step 6; update it.

- [ ] **Step 8: Commit** — `git add ser tests && git commit -m "feat: two-branch fusion CNN after Mengist et al."`

---

### Task 12: Validate the estimated laryngogram against EmoDB's real EGG

**Files:**
- Create: `ser/egg_validation.py`, `tests/test_egg_validation.py`

**Interfaces:**
- Consumes: `glottal_flow`, `f0_contour`, `F0_HOP`.
- Produces:
  - `compare(speech: np.ndarray, egg: np.ndarray) -> dict | None` — per-file metrics, `None` if fewer than 5 frames are voiced in both channels.
  - `validate(root: Path, n_jobs=-1) -> dict` — aggregate, written by the CLI to `web/public/stats/egg_validation.json`:
    ```
    {n_files, n_frames,
     f0_median_rel_error, f0_gross_error_rate,      # gross = relative error > 20 %
     voicing_agreement,
     waveform_corr_median, waveform_corr_q25, waveform_corr_q75,
     example: {file, sr, speech: float[640], egg: float[640], flow: float[640]}}
    ```
  - CLI `python -m ser.egg_validation` — downloads `https://database.syntheticspeech.de/emodb.zip` (113 MB) to `data/raw/emodb_egg/` if absent, then validates every stereo file under `wav_laryng/`.

Background: the laryngograph (EGG) measures vocal-fold *contact*, the IAIF output estimates glottal *airflow*. They are not the same signal — contact is high when flow is low, and EGG polarity differs between devices — so they are compared in two polarity-free ways: (1) the fundamental frequency each implies, frame by frame; (2) the peak absolute normalised cross-correlation of their time derivatives within ± 5 ms, which asks whether glottal closure events line up. Files: stereo 16 kHz, left = speech, right = EGG.

- [ ] **Step 1: Write the failing tests** — `tests/test_egg_validation.py`

```python
import numpy as np
import soundfile as sf

from ser import egg_validation as ev


def _fake_egg(f0, n, sr=16000):
    t = np.arange(n) / sr
    return (0.5 * np.sign(np.sin(2 * np.pi * f0 * t)) * np.abs(np.sin(2 * np.pi * f0 * t)) ** 0.3).astype(np.float32)


def test_compare_on_synthetic_pair(vowel):
    y, f0 = vowel
    m = ev.compare(y, _fake_egg(f0, len(y)))
    assert m["f0_rel_error"] < 0.03 and m["voicing_agreement"] > 0.8
    assert 0.3 < m["waveform_corr"] <= 1.0
    assert len(m["example"]["flow"]) == len(m["example"]["egg"]) == 640


def test_compare_detects_pitch_mismatch(vowel):
    y, f0 = vowel
    assert ev.compare(y, _fake_egg(f0 * 1.5, len(y)))["f0_rel_error"] > 0.2


def test_compare_returns_none_without_voicing():
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal(16000) * 0.05).astype(np.float32)
    assert ev.compare(noise, noise) is None


def test_validate_aggregates_stereo_files(tmp_path, vowel):
    y, f0 = vowel
    d = tmp_path / "wav_laryng"
    d.mkdir()
    for i in range(2):
        sf.write(d / f"0{i}a01Faxx.wav", np.stack([y, _fake_egg(f0, len(y))], axis=1), 16000)
    sf.write(d / "mono.wav", y, 16000)                       # ignored: not stereo
    out = ev.validate(tmp_path, n_jobs=1)
    assert out["n_files"] == 2 and out["f0_gross_error_rate"] < 0.05
    assert out["waveform_corr_q25"] <= out["waveform_corr_median"] <= out["waveform_corr_q75"]
```

Run: `pytest tests/test_egg_validation.py -v` — Expected: FAIL on import.

- [ ] **Step 2: Implement `ser/egg_validation.py`**

```python
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import correlate

from ser.config import DATA_DIR, SR, STATS_DIR
from ser.features import F0_HOP, f0_contour, glottal_flow

SEG = 640            # 40 ms
MAX_LAG = 80         # 5 ms
URL = "https://database.syntheticspeech.de/emodb.zip"


def _norm(x):
    x = x - x.mean()
    n = np.linalg.norm(x)
    return x / n if n > 0 else x


def _peak_corr(a, b):
    c = correlate(_norm(np.diff(a)), _norm(np.diff(b)), mode="full")
    mid = len(c) // 2
    return float(np.max(np.abs(c[mid - MAX_LAG:mid + MAX_LAG + 1])))


def compare(speech: np.ndarray, egg: np.ndarray):
    speech = speech / (np.max(np.abs(speech)) or 1.0)
    egg = egg / (np.max(np.abs(egg)) or 1.0)
    f0_a, v_a = f0_contour(speech.astype(np.float32))
    f0_e, v_e = f0_contour(egg.astype(np.float32))
    both = np.flatnonzero(v_a & v_e)
    if len(both) < 5:
        return None
    rel = np.abs(f0_a[both] - f0_e[both]) / f0_e[both]
    flow = glottal_flow(speech.astype(np.float32))
    starts = [i * F0_HOP for i in both if i * F0_HOP + SEG <= len(speech)]
    corrs = [_peak_corr(flow[s:s + SEG], egg[s:s + SEG]) for s in starts]
    if not corrs:
        return None
    best = starts[int(np.argsort(corrs)[len(corrs) // 2])]           # the median frame: representative, not cherry-picked
    seg = slice(best, best + SEG)
    return dict(
        f0_rel_error=float(np.median(rel)), f0_gross=float(np.mean(rel > 0.2)), n_frames=int(len(both)),
        voicing_agreement=float(np.mean(v_a == v_e)), waveform_corr=float(np.median(corrs)),
        example=dict(sr=SR, speech=np.round(speech[seg], 3).tolist(), egg=np.round(egg[seg], 3).tolist(),
                     flow=np.round(flow[seg], 3).tolist()),
    )


def _one(path: Path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    if y.shape[1] != 2 or sr != SR:
        return None
    m = compare(y[:, 0], y[:, 1])
    return None if m is None else m | {"file": path.name}


def validate(root: Path, n_jobs: int = -1) -> dict:
    files = sorted(Path(root).rglob("wav_laryng/*.wav"))
    rows = [r for r in Parallel(n_jobs=n_jobs)(delayed(_one)(p) for p in files) if r]
    if not rows:
        raise SystemExit(f"no usable stereo files under {root}")
    w = np.array([r["n_frames"] for r in rows], dtype=float)
    corr = np.array([r["waveform_corr"] for r in rows])
    median_file = rows[int(np.argsort(corr)[len(corr) // 2])]
    return dict(
        n_files=len(rows), n_frames=int(w.sum()),
        f0_median_rel_error=float(np.median([r["f0_rel_error"] for r in rows])),
        f0_gross_error_rate=float(np.average([r["f0_gross"] for r in rows], weights=w)),
        voicing_agreement=float(np.average([r["voicing_agreement"] for r in rows], weights=w)),
        waveform_corr_median=float(np.median(corr)),
        waveform_corr_q25=float(np.quantile(corr, 0.25)), waveform_corr_q75=float(np.quantile(corr, 0.75)),
        example=median_file["example"] | {"file": median_file["file"]},
    )


if __name__ == "__main__":
    from ser.data.download import _fetch_zip

    root = DATA_DIR / "raw" / "emodb_egg"
    if not any(root.rglob("wav_laryng/*.wav")):
        root.mkdir(parents=True, exist_ok=True)
        _fetch_zip(URL, root)
    result = validate(root)
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    (STATS_DIR / "egg_validation.json").write_text(json.dumps(result))
    print({k: v for k, v in result.items() if k != "example"})
```

- [ ] **Step 3: Run** `pytest tests/test_egg_validation.py -v` — Expected: 4 passed.

- [ ] **Step 4: Run on the real recordings** — `python -m ser.egg_validation` (816 files; a few minutes on all cores).
Expected: `n_files` near 816. Report whatever comes out. As orientation only: pitch from audio and from EGG normally agrees to within a few percent with a gross-error rate under ~10 %; the waveform correlation will be moderate, because airflow and contact are different physical quantities. A low correlation is a finding to report, not a bug to tune away — do **not** adjust IAIF parameters to raise this number, since the same code produced the training features. If `n_files` is 0, print `sf.info()` for three files: the channel layout or sample rate differs from the README, and `_one` must be corrected to match.

- [ ] **Step 5: Record** the printed metrics in `docs/results.md` under "Estimated vs measured laryngogram", with one sentence of interpretation.

- [ ] **Step 6: Commit** — `git add ser tests web/public/stats/egg_validation.json docs && git commit -m "feat: validate IAIF glottal estimate against EmoDB laryngograph recordings"`

---

### Task 13: Export weights and run every experiment

**Files:**
- Create: `ser/export.py`, `scripts/run_all.sh`, `tests/test_export.py`
- Modify: `.gitignore` (allow `api/weights/**/*.pt`)

**Interfaces:**
- Produces: `api/weights/<id>/{model.pt, card.json}` for every run, and `api/weights/index.json` = `[{id, arch, language, classes, input_kind, uar, accuracy}]`. This directory is the API's only model source (Plan 2). `resnet_ft` exports **head weights only** (`head.*` keys); the API rebuilds the ImageNet backbone from torchvision, so the committed file stays under 1 MB.
  - `export_all() -> list[dict]`; `load_exported(weights_dir: Path, run_id: str) -> tuple[nn.Module, dict]` — the loader the API calls.

- [ ] **Step 1: Write the failing test** — `tests/test_export.py`

```python
import json

import torch

from ser import export
from ser.models import build_model


def _run(tmp_path, arch):
    run = tmp_path / "runs" / f"{arch}_de"
    run.mkdir(parents=True)
    torch.save(build_model(arch, 3).state_dict(), run / "model.pt")
    (run / "card.json").write_text(json.dumps(dict(
        id=f"{arch}_de", arch=arch, language="de", classes=["anger", "sadness", "neutral"],
        input_kind="mel", scaler={}, protocol="holdout", n_train=1, n_val=1, n_test=1, train_seconds=1)))
    return run


def test_roundtrip_gives_identical_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(export, "WEIGHTS_DIR", tmp_path / "weights")
    monkeypatch.setattr(export, "_headline", lambda run_id: {"uar": 0.5, "accuracy": 0.5})
    for arch in ("scratch_cnn", "resnet_ft"):
        _run(tmp_path, arch)
    index = export.export_all()
    assert {e["id"] for e in index} == {"scratch_cnn_de", "resnet_ft_de"}

    x = torch.randn(1, 1, 64, 301)
    for arch in ("scratch_cnn", "resnet_ft"):
        original = build_model(arch, 3)
        original.load_state_dict(torch.load(tmp_path / "runs" / f"{arch}_de" / "model.pt"))
        loaded, card = export.load_exported(tmp_path / "weights", f"{arch}_de")
        with torch.no_grad():
            assert torch.allclose(original.eval()(x), loaded(x), atol=1e-6)
    assert (tmp_path / "weights" / "resnet_ft_de" / "model.pt").stat().st_size < 1_000_000
```

Run: `pytest tests/test_export.py -v` — Expected: FAIL on import.

- [ ] **Step 2: Implement `ser/export.py`**

```python
import json
import shutil
from pathlib import Path

import torch

from ser.config import RUNS_DIR, STATS_DIR, WEIGHTS_DIR
from ser.models import build_model


def _headline(run_id: str) -> dict:
    stats = json.loads((STATS_DIR / f"{run_id}.json").read_text())
    return {"uar": stats["metrics"]["uar"], "accuracy": stats["metrics"]["accuracy"]}


def export_all() -> list[dict]:
    index = []
    for run in sorted(p for p in RUNS_DIR.iterdir() if (p / "card.json").exists()):
        card = json.loads((run / "card.json").read_text())
        dest = WEIGHTS_DIR / card["id"]
        dest.mkdir(parents=True, exist_ok=True)
        state = torch.load(run / "model.pt", map_location="cpu")
        if card["arch"] == "resnet_ft":
            state = {k: v for k, v in state.items() if k.startswith("head.")}
        torch.save(state, dest / "model.pt")
        shutil.copy(run / "card.json", dest / "card.json")
        index.append({k: card[k] for k in ("id", "arch", "language", "classes", "input_kind")}
                     | _headline(card["id"]))
    (WEIGHTS_DIR / "index.json").write_text(json.dumps(index, indent=2))
    return index


def load_exported(weights_dir: Path, run_id: str):
    card = json.loads((weights_dir / run_id / "card.json").read_text())
    model = build_model(card["arch"], len(card["classes"]))
    state = torch.load(weights_dir / run_id / "model.pt", map_location="cpu")
    model.load_state_dict(state, strict=card["arch"] != "resnet_ft")
    return model.eval(), card


if __name__ == "__main__":
    for entry in export_all():
        print(entry["id"], f"UAR {entry['uar']:.3f}")
```

- [ ] **Step 3: Run** `pytest tests/test_export.py -v` — Expected: 1 passed.

- [ ] **Step 4: Allow exported weights in git** — in `.gitignore`, after the `*.pt` line add:

```
!api/weights/**/*.pt
```

- [ ] **Step 5: Write `scripts/run_all.sh`**

```bash
#!/usr/bin/env bash
# Train every (architecture, language) pair on CPU, then evaluate and export.
set -euo pipefail
ARCHS="${ARCHS:-mlp mlp_ovr scratch_cnn dilated_cnn fusion_cnn resnet_ft}"
LANGS="${LANGS:-de en es pt multi}"
mkdir -p runs/logs
for arch in $ARCHS; do
  for lang in $LANGS; do
    if [ -f "runs/${arch}_${lang}/card.json" ]; then echo "skip ${arch}_${lang}"; continue; fi
    python -m ser.train --arch "$arch" --language "$lang" 2>&1 | tee "runs/logs/${arch}_${lang}.log"
  done
done
python -m ser.evaluate
python -m ser.export
```

`chmod +x scripts/run_all.sh`. The loop is resumable: finished runs are skipped.

- [ ] **Step 6: Run everything**

Run: `scripts/run_all.sh` (start it in the background; MLPs finish in minutes, the CNN × multilingual runs are the long ones).
Expected: 30 run directories (6 architectures × 5 language sets), `web/public/stats/index.json` with 30 runs, `api/weights/index.json` with 30 entries.

- [ ] **Step 7: Review the numbers before trusting them**

Read the printed table. Check: every UAR is above chance for its class count; no run reports accuracy above ~0.95 on a speaker-independent split (that signals leakage — re-check `assign_splits` output for that corpus); CNNs on `multi` are not worse than chance on any single language in the cross-lingual diagonal. Write the table and any anomalies into `docs/results.md`.

- [ ] **Step 8: Commit**

```bash
git add ser scripts tests .gitignore api/weights web/public/stats docs/results.md
git commit -m "feat: export weights, run all CPU experiments, publish stats"
```

---

## Deferred to the GPU phase (separate plan, written when GPU access exists)

- Transformer: frozen wav2vec 2.0 / HuBERT / emotion2vec embeddings + MLP head can run on CPU and is the first task of that plan; full fine-tuning needs the GPU.
- Diffusion: class-conditional DDPM over log-mel spectrograms as augmentation for `scratch_cnn`.

Both plug into this plan's interfaces unchanged: a new entry in `ARCHS`/`INPUT_KIND`, a new cache kind, and the same `train_run` → `run_stats` → `export_all` path.
