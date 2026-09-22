import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient


@pytest.fixture
def client(weights_dir, monkeypatch):
    monkeypatch.setenv("SER_WEIGHTS_DIR", str(weights_dir))
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://example.azurestaticapps.net")
    from api.main import create_app
    return TestClient(create_app())


def _wav(y):
    buf = io.BytesIO()
    sf.write(buf, y, 16000, format="WAV")
    return buf.getvalue()


def test_health_and_models(client):
    assert client.get("/health").json() == {"status": "ok", "models": 3}
    assert {m["id"] for m in client.get("/models").json()["models"]} == {"scratch_cnn_de", "mlp_de", "fusion_cnn_de"}


def test_predict_ok(client, vowel):
    r = client.post("/predict", files={"audio": ("a.wav", _wav(np.tile(vowel[0], 2)), "audio/wav")},
                    data={"models": ["scratch_cnn_de", "mlp_de"]})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 2


@pytest.mark.parametrize("payload,models,status,fragment", [
    (b"garbage", ["mlp_de"], 422, "could not decode"),
    (None, ["nope"], 404, "unknown model"),
    (None, [], 422, "at least one model"),
    (None, ["mlp_de"] * 9, 422, "at most 8"),
])
def test_predict_errors(client, vowel, payload, models, status, fragment):
    body = payload if payload is not None else _wav(np.tile(vowel[0], 2))
    r = client.post("/predict", files={"audio": ("a.wav", body, "audio/wav")}, data={"models": models})
    assert r.status_code == status and fragment in r.json()["detail"]


def test_predict_rejects_large_upload(client):
    r = client.post("/predict", files={"audio": ("a.wav", b"0" * (10 * 1024 * 1024 + 1), "audio/wav")},
                    data={"models": ["mlp_de"]})
    assert r.status_code == 413


def test_predict_rejects_large_upload_early_from_content_length(client):
    # A forged/oversized Content-Length header must be rejected before the body is read,
    # not just after Starlette has buffered it. httpx/TestClient preserves an explicit
    # content-length header rather than recomputing it from the (tiny) actual body.
    r = client.post("/predict", data={"models": ["mlp_de"]},
                    files={"audio": ("a.wav", b"tiny", "audio/wav")},
                    headers={"content-length": str(20 * 1024 * 1024)})
    assert r.status_code == 413 and r.json()["detail"] == "audio file is larger than 10 MB"


def test_unknown_model_skips_registry_load(client, vowel, monkeypatch):
    from api.registry import Registry
    calls = []

    def spy_get(self, run_id):
        calls.append(run_id)
        raise KeyError(run_id)

    monkeypatch.setattr(Registry, "get", spy_get)
    r = client.post("/predict", files={"audio": ("a.wav", _wav(np.tile(vowel[0], 2)), "audio/wav")},
                    data={"models": ["nope"]})
    assert r.status_code == 404
    assert calls == []


def test_silence_is_422(client):
    rng = np.random.default_rng(0)
    r = client.post("/predict", data={"models": ["mlp_de"]},
                    files={"audio": ("a.wav", _wav((rng.standard_normal(32000) * 0.05).astype(np.float32)), "audio/wav")})
    assert r.status_code == 422 and "no voiced speech" in r.json()["detail"]


def test_cors_allows_only_configured_origin(client):
    ok = client.options("/predict", headers={"Origin": "https://example.azurestaticapps.net",
                                             "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "https://example.azurestaticapps.net"
    bad = client.options("/predict", headers={"Origin": "https://evil.example",
                                              "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers
