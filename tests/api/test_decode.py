import io
import subprocess

import numpy as np
import pytest
import soundfile as sf

from api.decode import MAX_SECONDS, DecodeError, decode


def _wav(seconds, sr=44100):
    t = np.arange(int(seconds * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def test_decodes_wav_to_16k_mono():
    y = decode(_wav(1.0))
    assert y.dtype == np.float32 and abs(len(y) - 16000) < 50
    assert np.max(np.abs(y)) == pytest.approx(0.97, abs=1e-2)


def test_decodes_webm_opus():
    webm = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "wav", "-i", "pipe:0", "-c:a", "libopus", "-f", "webm", "pipe:1"],
        input=_wav(1.0), capture_output=True, check=True).stdout
    assert abs(len(decode(webm)) - 16000) < 400


def test_truncates_long_audio():
    assert len(decode(_wav(MAX_SECONDS + 3))) == MAX_SECONDS * 16000


def test_rejects_garbage():
    with pytest.raises(DecodeError, match="could not decode"):
        decode(b"definitely not audio")


def test_rejects_short():
    with pytest.raises(DecodeError, match="too short"):
        decode(_wav(0.2))


def test_rejects_ffmpeg_timeout(monkeypatch):
    def _raise(*args, **kwargs):
        raise subprocess.TimeoutExpired("ffmpeg", 30)

    monkeypatch.setattr(subprocess, "run", _raise)
    with pytest.raises(DecodeError, match="could not decode"):
        decode(_wav(1.0))
