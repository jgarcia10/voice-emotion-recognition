import numpy as np
import pytest

from ser.features.glottal import _FRAME, F0_HOP, _iaif_frame, f0_contour, glottal_flow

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


def test_iaif_frame_suppresses_edge_transient(vowel):
    """Regression for finding 1: every lfilter/_integrate call in
    `_iaif_frame` used to start from zero state, producing a sharp
    cold-start "click" (a large first-sample-to-sample jump) at the start
    of every frame — which recurs every 256-sample hop once `glottal_flow`
    overlap-adds frames. The ramp-extension fix must shrink that onset jump
    well below its pre-fix size, averaged over many frames so the result
    isn't dominated by where a given frame happens to land in the pitch
    cycle. Measured: old code's mean onset jump over this sweep was ~0.33;
    the fixed code's is ~0.055.
    """
    y, _ = vowel
    p_vt = SR // 1000 + 2
    starts = range(200, len(y) - _FRAME, 733)
    onset_jumps = [
        np.max(np.abs(np.diff(_iaif_frame(y[s : s + _FRAME].astype(np.float64), p_vt)[:6])))
        for s in starts
    ]
    assert np.mean(onset_jumps) < 0.15


def test_glottal_flow_rejects_wrong_sample_rate(vowel):
    y, _ = vowel
    with pytest.raises(ValueError, match="16000"):
        glottal_flow(y, sr=8000)


def test_f0_contour_rejects_wrong_sample_rate(vowel):
    y, _ = vowel
    with pytest.raises(ValueError, match="16000"):
        f0_contour(y, sr=8000)
