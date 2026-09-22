import json

import numpy as np
import pandas as pd
import pytest

from ser import config, train
from ser.models import ARCHS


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


@pytest.mark.parametrize("arch", ARCHS)
def test_one_epoch_run_writes_artifacts(arch, tiny_world):
    out = train.train_run(arch, "de", epochs=1)
    card = json.loads((out / "card.json").read_text())
    assert card["classes"] == ["anger", "sadness", "neutral"]
    assert card["protocol"] == "cv5"            # 6 speakers <= threshold
    assert (out / "model.pt").exists()
    preds = np.load(out / "test_predictions.npz")
    assert preds["probs"].shape == (len(preds["y_true"]), 3)
    assert np.allclose(preds["probs"].sum(1), 1, atol=1e-4)
    assert (arch in ("mlp", "mlp_ovr")) == bool(card["scaler"])
