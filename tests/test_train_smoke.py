import json

import numpy as np
import pytest

from ser import train
from ser.models import ARCHS, INPUT_KIND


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
    assert (INPUT_KIND[arch] != "mel") == bool(card["scaler"])
