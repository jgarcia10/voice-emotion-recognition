import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from ser import train

SR = 16000


@pytest.fixture
def tiny_world(tmp_path, monkeypatch):
    """24 fake utterances, 6 speakers, 3 classes, with random cached features."""
    rng = np.random.default_rng(0)
    rows = []
    for s in range(6):
        for i, label in enumerate(["anger", "sadness", "neutral"] * 2):
            uid = f"fake_{s}_{i}"
            rows.append(dict(utt_id=uid, path="x", corpus="fake", language="de",
                             speaker=f"fake:{s}", sex="f", label=label,
                             split=["train", "train", "train", "train", "val", "test"][s]))
            for kind, shape, dt in (("mel", (64, 301), np.float16), ("feat", (73,), np.float32)):
                p = tmp_path / "cache" / kind
                p.mkdir(parents=True, exist_ok=True)
                np.save(p / f"{uid}.npy", rng.standard_normal(shape).astype(dt))
    df = pd.DataFrame(rows)
    monkeypatch.setattr(train, "CACHE_DIR", tmp_path / "cache", raising=False)
    monkeypatch.setattr("ser.torch_data.CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(train, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(train, "load_manifest", lambda: df)
    return tmp_path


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


def _pulse(n_open):
    t = np.arange(n_open) / n_open
    return 0.5 * (1 - np.cos(np.pi * t)) * (t < 0.67) + np.cos(
        np.pi * (t - 0.67) / 0.66
    ) * (t >= 0.67)


@pytest.fixture
def synth_vowel():
    """Factory for a Rosenberg-like pulse-train vowel through two formants,
    like `vowel` but with per-cycle relative period jitter and/or amplitude
    shimmer injected, so tests can check that jitter/shimmer measurements
    track a known ground truth.
    """

    def _make(
        f0=120.0,
        seconds=1.0,
        period_jitter=0.0,
        amp_shimmer=0.0,
        seed=0,
        formants=((700, 90), (1200, 110)),
        sr=SR,
    ):
        rng = np.random.default_rng(seed)
        n_samples = int(sr * seconds)
        base_period = sr / f0
        # Open-quotient duration is fixed at the *nominal* period, not the
        # per-cycle jittered one: deriving it from the jittered period would
        # correlate each cycle's closure instant with 0.6x of its own
        # injected perturbation, damping the closure-to-closure period
        # jitter actually present in the signal to well under the injected
        # `period_jitter` value (verified empirically - this was task 4 fix
        # round 2's finding 6c root cause, not GCI-detection imprecision).
        n_open = max(4, int(round(0.6 * base_period)))
        pulse = _pulse(n_open)
        flow = np.zeros(n_samples + int(base_period) + 2)
        pos = 0.0
        while pos < len(flow) - base_period:
            period = base_period * (1 + rng.uniform(-period_jitter, period_jitter))
            amp = 1 + rng.uniform(-amp_shimmer, amp_shimmer)
            start = int(round(pos))
            flow[start:start + n_open] += pulse * amp
            pos += period
        flow = flow[:n_samples]
        excitation = np.diff(flow, prepend=0.0)
        y = excitation
        for f, bw in formants:
            b, a = _resonator(f, bw, sr)
            y = lfilter(b, a, y)
        peak = np.max(np.abs(y))
        y = (y / peak * 0.9) if peak > 0 else y
        return y.astype(np.float32)

    return _make
