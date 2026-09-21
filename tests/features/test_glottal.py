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
