import json

import numpy as np
import pytest

from api.analysis import NoVoiceError, analyse
from api.registry import Registry


def _speechlike(vowel, seconds=2):
    return np.tile(vowel[0], seconds)


def test_registry_lists_and_caches(weights_dir):
    reg = Registry(weights_dir)
    assert {m["id"] for m in reg.index} == {"scratch_cnn_de", "mlp_de", "fusion_cnn_de"}
    assert set(reg.ids_for("de")) == {"mlp_de", "scratch_cnn_de", "fusion_cnn_de"} and reg.ids_for("fr") == []
    assert reg.get("mlp_de")[0] is reg.get("mlp_de")[0]
    with pytest.raises(KeyError):
        reg.get("nope")


def test_analyse_schema(weights_dir, vowel):
    out = analyse(_speechlike(vowel), Registry(weights_dir), ["scratch_cnn_de", "mlp_de"])
    json.dumps(out)
    assert out["duration_s"] == pytest.approx(2.0, abs=0.01)
    assert len(out["mel"]["data"]) == 64 and len(out["mel"]["data"][0]) == 201
    assert len(out["f0"]["data"]) == 101 and out["voiced_ratio"] > 0.8
    assert len(out["glottal"]["zoom"]["flow"]) == len(out["glottal"]["zoom"]["speech"]) == 640
    assert len(out["glottal"]["envelope"]) <= 1200
    assert [p["model_id"] for p in out["predictions"]] == ["scratch_cnn_de", "mlp_de"]
    for p in out["predictions"]:
        assert abs(sum(p["probs"]) - 1) < 1e-4 and p["top"] in p["classes"]


def test_analyse_fusion_model(weights_dir, vowel):
    out = analyse(_speechlike(vowel), Registry(weights_dir), ["fusion_cnn_de"])
    assert len(out["predictions"]) == 1
    p = out["predictions"][0]
    assert p["arch"] == "fusion_cnn"
    assert abs(sum(p["probs"]) - 1) < 1e-4


def test_analyse_rejects_noise(weights_dir):
    rng = np.random.default_rng(0)
    with pytest.raises(NoVoiceError):
        analyse((rng.standard_normal(32000) * 0.05).astype(np.float32), Registry(weights_dir), ["mlp_de"])
