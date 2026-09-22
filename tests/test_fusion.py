import json

import numpy as np
import torch

from ser.models import INPUT_KIND, build_model, count_trainable


def test_fusion_forward_and_kind():
    assert INPUT_KIND["fusion_cnn"] == "both"
    model = build_model("fusion_cnn", n_classes=7).eval()
    with torch.no_grad():
        out = model([torch.randn(2, 1, 64, 301), torch.randn(2, 73)])
    assert out.shape == (2, 7)
    assert count_trainable(model) < 2_000_000


def test_fusion_uses_both_branches():
    model = build_model("fusion_cnn", n_classes=4).eval()
    mel, feat = torch.randn(1, 1, 64, 301), torch.randn(1, 73)
    with torch.no_grad():
        base = model([mel, feat])
        assert not torch.allclose(base, model([mel, feat + 1.0]))
        assert not torch.allclose(base, model([mel + 1.0, feat]))


def test_fusion_trains_and_saves_scaler(tiny_world):
    from ser import train
    out = train.train_run("fusion_cnn", "de", epochs=1)
    card = json.loads((out / "card.json").read_text())
    assert card["input_kind"] == "both" and len(card["scaler"]["mean"]) == 73
    probs = np.load(out / "test_predictions.npz")["probs"]
    assert np.allclose(probs.sum(1), 1, atol=1e-4)
