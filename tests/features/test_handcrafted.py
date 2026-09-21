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
