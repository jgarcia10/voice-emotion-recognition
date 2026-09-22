import json

import numpy as np
import torch

from ser import evaluate
from ser.models import build_model


def _fake_run(tmp_path, arch="mlp"):
    run = tmp_path / f"{arch}_de"
    run.mkdir()
    classes = ["anger", "sadness", "neutral"]
    y = np.array([0, 0, 1, 1, 2, 2])
    probs = np.eye(3)[[0, 1, 1, 1, 2, 0]] * 0.8 + 0.2 / 3
    np.savez(run / "test_predictions.npz", y_true=y, probs=probs)
    (run / "history.json").write_text(json.dumps({"epoch": [1], "train_loss": [1.0], "val_loss": [1.0], "val_uar": [0.5]}))
    (run / "card.json").write_text(json.dumps(dict(
        id=f"{arch}_de", arch=arch, language="de", classes=classes, input_kind="feat",
        scaler={"mean": [0] * 73, "std": [1] * 73}, protocol="holdout",
        n_train=10, n_val=2, n_test=6, train_seconds=1.0)))
    torch.save(build_model(arch, 3).state_dict(), run / "model.pt")
    return run


def test_run_stats_metrics(tmp_path):
    s = evaluate.run_stats(_fake_run(tmp_path))
    assert s["metrics"]["accuracy"] == 4 / 6
    assert s["confusion"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert abs(s["metrics"]["uar"] - (0.5 + 1.0 + 0.5) / 3) < 1e-9
    assert [c["label"] for c in s["per_class"]] == ["anger", "sadness", "neutral"]
    assert s["params"] > 0 and s["latency_ms"] > 0 and s["size_mb"] > 0
    json.dumps(s)                       # must be JSON-serialisable


def test_cross_lingual_skips_run_dir_without_card_json(tmp_path, monkeypatch):
    import ser.data.manifest

    def _must_not_read():
        raise AssertionError("manifest must not be read")

    monkeypatch.setattr(evaluate, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(ser.data.manifest, "load_manifest", _must_not_read)
    (tmp_path / "mlp_de").mkdir()       # in-progress run: dir exists, card.json not written yet
    result = evaluate.cross_lingual("mlp")
    assert result == {"languages": [], "uar": []}
