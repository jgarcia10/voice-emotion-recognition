import time

import numpy as np
import torch

from ser.config import SR
from ser.features import F0_HOP, f0_contour, feature_vector, glottal_flow, log_mel
from ser.train import _probs

ZOOM = 640            # 40 ms
ENVELOPE_POINTS = 1200


class NoVoiceError(ValueError):
    pass


def _envelope(x: np.ndarray, points: int) -> list[float]:
    n = max(1, len(x) // points)
    trimmed = np.abs(x[: len(x) // n * n]).reshape(-1, n).max(1)
    return np.round(trimmed[:points], 3).tolist()


def _zoom(y, flow, f0, voiced):
    frames = np.flatnonzero(voiced)
    energy = [float(np.sum(y[i * F0_HOP:i * F0_HOP + ZOOM] ** 2)) for i in frames]
    start = int(frames[int(np.argmax(energy))] * F0_HOP)
    start = min(start, max(0, len(y) - ZOOM))

    def seg(x):
        s = x[start:start + ZOOM]
        s = np.pad(s, (0, ZOOM - len(s)))
        peak = np.max(np.abs(s))
        return np.round(s / peak if peak > 0 else s, 3).tolist()

    return dict(start_s=round(start / SR, 3), sr=SR, flow=seg(flow), speech=seg(y))


def analyse(y: np.ndarray, registry, model_ids: list[str]) -> dict:
    t0 = time.perf_counter()
    f0, voiced = f0_contour(y)
    if voiced.mean() < 0.05:
        raise NoVoiceError("no voiced speech detected")
    flow = glottal_flow(y)
    feat = feature_vector(y, f0=f0, voiced=voiced, flow=flow)
    mel_fixed = log_mel(y, fixed=True)
    mel_full = log_mel(y, fixed=False)
    features_ms = (time.perf_counter() - t0) * 1000

    predictions = []
    for run_id in model_ids:
        model, card = registry.get(run_id)
        t1 = time.perf_counter()
        mel_x = torch.from_numpy(mel_fixed)[None, None]
        if card["input_kind"] == "mel":
            x = mel_x
        else:
            mean, std = np.asarray(card["scaler"]["mean"]), np.asarray(card["scaler"]["std"])
            feat_x = torch.from_numpy(((feat - mean) / std).astype(np.float32))[None]
            x = [mel_x, feat_x] if card["input_kind"] == "both" else feat_x
        with torch.no_grad():
            probs = _probs(card["arch"], model(x))[0].numpy()
        predictions.append(dict(
            model_id=run_id, arch=card["arch"], language=card["language"], classes=card["classes"],
            probs=[round(float(p), 4) for p in probs], top=card["classes"][int(probs.argmax())],
            latency_ms=round((time.perf_counter() - t1) * 1000, 1),
        ))

    return dict(
        duration_s=round(len(y) / SR, 3),
        mel=dict(data=np.round(mel_full, 1).tolist(), hop_s=0.01),
        f0=dict(data=[None if not v else round(float(h), 1) for h, v in zip(f0, voiced)], hop_s=F0_HOP / SR),
        glottal=dict(envelope=_envelope(flow, ENVELOPE_POINTS), zoom=_zoom(y, flow, f0, voiced)),
        voiced_ratio=round(float(voiced.mean()), 3),
        predictions=predictions,
        timings=dict(features_ms=round(features_ms, 1), total_ms=round((time.perf_counter() - t0) * 1000, 1)),
    )
