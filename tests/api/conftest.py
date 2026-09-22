import json

import pytest
import torch

from ser.models import INPUT_KIND, build_model

CLASSES = ["anger", "happiness", "sadness", "neutral"]


@pytest.fixture
def weights_dir(tmp_path):
    index = []
    for arch in ("scratch_cnn", "mlp", "fusion_cnn"):
        run_id = f"{arch}_de"
        d = tmp_path / run_id
        d.mkdir()
        torch.manual_seed(0)
        torch.save(build_model(arch, len(CLASSES)).state_dict(), d / "model.pt")
        card = dict(id=run_id, arch=arch, language="de", classes=CLASSES, input_kind=INPUT_KIND[arch],
                    scaler={"mean": [0.0] * 73, "std": [1.0] * 73} if arch in ("mlp", "fusion_cnn") else {})
        (d / "card.json").write_text(json.dumps(card))
        index.append({k: card[k] for k in ("id", "arch", "language", "classes", "input_kind")}
                     | {"uar": 0.5, "accuracy": 0.5})
    (tmp_path / "index.json").write_text(json.dumps(index))
    return tmp_path
