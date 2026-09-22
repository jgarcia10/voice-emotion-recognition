import json

import pytest
import torch

from ser import export
from ser.models import build_model


def _run(tmp_path, arch, speaker_independent=True):
    run = tmp_path / "runs" / f"{arch}_de"
    run.mkdir(parents=True)
    torch.save(build_model(arch, 3).state_dict(), run / "model.pt")
    (run / "card.json").write_text(json.dumps(dict(
        id=f"{arch}_de", arch=arch, language="de", classes=["anger", "sadness", "neutral"],
        input_kind="mel", scaler={}, protocol="holdout", n_train=1, n_val=1, n_test=1, train_seconds=1,
        speaker_independent=speaker_independent)))
    return run


def test_roundtrip_gives_identical_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(export, "WEIGHTS_DIR", tmp_path / "weights")
    monkeypatch.setattr(export, "_headline", lambda run_id: {"uar": 0.5, "accuracy": 0.5})
    _run(tmp_path, "scratch_cnn", speaker_independent=True)
    _run(tmp_path, "resnet_ft", speaker_independent=False)
    index = export.export_all()
    assert {e["id"] for e in index} == {"scratch_cnn_de", "resnet_ft_de"}
    assert {e["id"]: e["speaker_independent"] for e in index} == {
        "scratch_cnn_de": True, "resnet_ft_de": False,
    }

    x = torch.randn(1, 1, 64, 301)
    for arch in ("scratch_cnn", "resnet_ft"):
        original = build_model(arch, 3)
        original.load_state_dict(torch.load(tmp_path / "runs" / f"{arch}_de" / "model.pt"))
        loaded, card = export.load_exported(tmp_path / "weights", f"{arch}_de")
        with torch.no_grad():
            assert torch.allclose(original.eval()(x), loaded(x), atol=1e-6)
    assert (tmp_path / "weights" / "resnet_ft_de" / "model.pt").stat().st_size < 1_000_000


def test_headline_reports_missing_stats(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "STATS_DIR", tmp_path / "stats")
    with pytest.raises(SystemExit, match=r"ser\.evaluate"):
        export._headline("missing_run")
