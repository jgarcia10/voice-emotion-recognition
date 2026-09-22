import subprocess

import numpy as np

from ser.config import SR
from ser.features import load_audio

MAX_SECONDS = 10


class DecodeError(ValueError):
    pass


def decode(data: bytes) -> np.ndarray:
    try:
        proc = subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-protocol_whitelist", "pipe,crypto,data",
             "-i", "pipe:0", "-ac", "1", "-ar", str(SR),
             "-t", str(MAX_SECONDS), "-f", "wav", "pipe:1"],
            input=data, capture_output=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        raise DecodeError("could not decode audio")
    if proc.returncode != 0 or len(proc.stdout) < 100:
        raise DecodeError("could not decode audio")
    try:
        y = load_audio(proc.stdout)
    except ValueError as exc:
        raise DecodeError(str(exc)) from exc
    return y[: MAX_SECONDS * SR]
