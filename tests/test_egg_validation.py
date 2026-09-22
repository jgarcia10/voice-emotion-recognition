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
