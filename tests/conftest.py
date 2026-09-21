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
