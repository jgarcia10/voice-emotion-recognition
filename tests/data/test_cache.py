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


def test_cache_one_accepts_short_clip(tmp_path, monkeypatch, vowel):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    wav = tmp_path / "short.wav"
    sf.write(wav, vowel[0][:int(0.3 * 16000)], 16000)
    assert cache.cache_one("u3", str(wav))
    assert np.load(tmp_path / "mel" / "u3.npy").shape == (64, 301)
    assert np.load(tmp_path / "feat" / "u3.npy").shape == (73,)
