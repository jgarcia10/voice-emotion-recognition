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


def test_load_audio_min_seconds_override():
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(0.3 * config.SR), dtype=np.float32) + 0.1, config.SR, format="WAV")
    audio_bytes = buf.getvalue()
    with pytest.raises(ValueError, match="too short"):
        load_audio(audio_bytes)
    assert len(load_audio(audio_bytes, min_seconds=0.2)) == int(0.3 * config.SR)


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
