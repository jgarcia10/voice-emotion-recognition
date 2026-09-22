import io
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from ser.config import CLIP_SAMPLES, SR

MIN_SECONDS = 0.5


def load_audio(src, min_seconds: float = MIN_SECONDS) -> np.ndarray:
    handle = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(Path(src))
    y, sr = sf.read(handle, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    if len(y) < min_seconds * SR:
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
