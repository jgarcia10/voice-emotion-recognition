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
