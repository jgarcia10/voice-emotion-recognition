# Plan 2 — API, Web App and Azure Deployment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A FastAPI inference service and a React glassmorphism front-end with a real-time spectrogram, deployed to Azure (Container Apps + Static Web Apps) from a private GitHub repository.

**Architecture:** The API imports `ser.features` and `ser.export.load_exported` from Plan 1, so serving computes exactly the training features. The front-end is fully static: Stats and Comparison read `web/public/stats/*.json`; only the Live Demo calls the API. The live spectrogram is drawn in the browser from a Web Audio `AnalyserNode`, independent of the API, so the page is animated before any network call.

**Tech Stack:** FastAPI, uvicorn, ffmpeg, PyTorch CPU · Vite, React 18, TypeScript, Tailwind CSS v4, Framer Motion, React Router, Recharts, Vitest + Testing Library · Azure Container Registry, Container Apps, Static Web Apps, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-09-22-voice-emotion-recognition-design.md` (sections 8, 9)

**Depends on Plan 1:** `ser.features.{load_audio, log_mel, f0_contour, glottal_flow, feature_vector, F0_HOP}`, `ser.export.load_exported(weights_dir, run_id) -> (model, card)`, `ser.train._probs`, `ser.models.INPUT_KIND`, `api/weights/index.json`, `web/public/stats/{index.json,<id>.json}`. Tasks 1–3 and 5–9 can be built against fixtures before Plan 1's training finishes; Tasks 4 and 10 need the real weights and stats.

## Global Constraints

- Audio is processed in memory and discarded. Nothing the user records is written to disk or logged.
- The laryngogram is always labelled "estimated" in the UI.
- Spanish results carry a visible "speaker independence not guaranteed" note wherever `speaker_independent` is false.
- The comparison never ranks runs with different class counts on one axis without showing the class count and chance level.
- One colour per emotion, identical in every chart (defined once in `web/src/lib/emotions.ts`).
- The UI respects `prefers-reduced-motion` and works at 360 px width with no horizontal page scroll.
- API limits: upload ≤ 10 MB, clip ≥ 0.5 s, analysed audio capped at 10 s.
- CORS allows only origins listed in the `ALLOWED_ORIGINS` env var (comma-separated) plus `http://localhost:5173`.
- Azure: resource group `rg-ser-demo`, location `westeurope`. Container App min replicas 0, max 2, 2 vCPU / 4 GiB.
- Before writing any chart component, load the `dataviz` skill and follow it.
- Commit after every task. Commit messages end with `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>`.

## File Structure

```
api/
  __init__.py
  main.py              FastAPI app, routes, CORS, error mapping
  decode.py            any browser audio container -> 16 kHz waveform (ffmpeg)
  registry.py          lazy model cache over api/weights/
  analysis.py          waveform -> display signals + per-model predictions
  requirements.txt
  Dockerfile
  weights/             (from Plan 1)
tests/api/             conftest.py (fixture weights), test_decode.py, test_api.py
scripts/deploy_api.sh  ACR build + Container App create/update
web/
  index.html, package.json, vite.config.ts, tsconfig.json
  public/stats/        (from Plan 1)
  src/
    main.tsx, App.tsx
    styles/index.css           design tokens, glass, backdrop
    lib/emotions.ts            emotion colours + labels
    lib/colormap.ts            spectrogram colour map
    lib/api.ts                 types, wake(), getModels(), predict()
    lib/stats.ts               types + fetchers for stats JSON
    hooks/useRecorder.ts       MediaRecorder + AnalyserNode
    components/                Glass, Backdrop, Nav, RecordButton, LiveSpectrogram,
                               MelHeatmap, SignalPlot, EmotionBars, ConfusionMatrix, Metric
    pages/                     Demo, Stats, Compare, About
    test/                      setup.ts, fixtures/
.github/workflows/web.yml      build, test, deploy to Static Web Apps
```

---

### Task 1: Audio decoding

**Files:**
- Create: `api/__init__.py`, `api/decode.py`, `api/requirements.txt`, `tests/api/test_decode.py`

**Interfaces:**
- Produces: `decode(data: bytes) -> np.ndarray` — float32 mono 16 kHz, peak-normalised, truncated to 10 s. Raises `DecodeError("could not decode audio")` for undecodable input and `DecodeError("audio too short")` under 0.5 s. `MAX_SECONDS = 10`.

Browsers record WebM/Opus (Chrome, Firefox) or MP4/AAC (Safari); libsndfile reads neither, so ffmpeg transcodes to WAV in a pipe and `load_audio` does the rest.

- [ ] **Step 1:** `sudo apt-get install -y ffmpeg` if `ffmpeg -version` fails. Write `api/requirements.txt`:

```
fastapi
uvicorn[standard]
python-multipart
httpx
```
`uv pip install -r api/requirements.txt`

- [ ] **Step 2: Write the failing tests** — `tests/api/test_decode.py`

```python
import io
import subprocess

import numpy as np
import pytest
import soundfile as sf

from api.decode import MAX_SECONDS, DecodeError, decode


def _wav(seconds, sr=44100):
    t = np.arange(int(seconds * sr)) / sr
    buf = io.BytesIO()
    sf.write(buf, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def test_decodes_wav_to_16k_mono():
    y = decode(_wav(1.0))
    assert y.dtype == np.float32 and abs(len(y) - 16000) < 50
    assert np.max(np.abs(y)) == pytest.approx(0.97, abs=1e-2)


def test_decodes_webm_opus():
    webm = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "wav", "-i", "pipe:0", "-c:a", "libopus", "-f", "webm", "pipe:1"],
        input=_wav(1.0), capture_output=True, check=True).stdout
    assert abs(len(decode(webm)) - 16000) < 400


def test_truncates_long_audio():
    assert len(decode(_wav(MAX_SECONDS + 3))) == MAX_SECONDS * 16000


def test_rejects_garbage():
    with pytest.raises(DecodeError, match="could not decode"):
        decode(b"definitely not audio")


def test_rejects_short():
    with pytest.raises(DecodeError, match="too short"):
        decode(_wav(0.2))
```

Run: `pytest tests/api/test_decode.py -v` — Expected: FAIL on import.

- [ ] **Step 3: Implement `api/decode.py`** (`api/__init__.py` is empty)

```python
import subprocess

import numpy as np

from ser.config import SR
from ser.features import load_audio

MAX_SECONDS = 10


class DecodeError(ValueError):
    pass


def decode(data: bytes) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(SR),
         "-t", str(MAX_SECONDS), "-f", "wav", "pipe:1"],
        input=data, capture_output=True, timeout=30,
    )
    if proc.returncode != 0 or len(proc.stdout) < 100:
        raise DecodeError("could not decode audio")
    try:
        y = load_audio(proc.stdout)
    except ValueError as exc:
        raise DecodeError(str(exc)) from exc
    return y[: MAX_SECONDS * SR]
```

- [ ] **Step 4: Run** `pytest tests/api/test_decode.py -v` — Expected: 5 passed.
- [ ] **Step 5: Commit** — `git add api tests && git commit -m "feat(api): ffmpeg audio decoding"`

---

### Task 2: Model registry and analysis

**Files:**
- Create: `api/registry.py`, `api/analysis.py`, `tests/api/conftest.py`, `tests/api/test_analysis.py`

**Interfaces:**
- Consumes: `load_exported`, `INPUT_KIND`, `_probs`, feature functions.
- Produces:
  - `Registry(weights_dir: Path)`: `.index -> list[dict]` (contents of `index.json`), `.get(run_id) -> (model, card)` cached, raises `KeyError` if unknown; `.ids_for(language) -> list[str]`.
  - `analyse(y: np.ndarray, registry: Registry, model_ids: list[str]) -> dict` — the `/predict` response body (schema below). Raises `NoVoiceError("no voiced speech detected")` when the voiced ratio is under 0.05.
  - Fixture `weights_dir` (in `tests/api/conftest.py`): a temp weights directory with randomly initialised `scratch_cnn_de` and `mlp_de`.

Response schema:

```
{
  duration_s: float,
  mel:     {data: float[64][T], hop_s: 0.01},          # full clip, not the 3 s crop; 1 decimal
  f0:      {data: (float|null)[], hop_s: 0.02},
  glottal: {envelope: float[<=1200],                    # whole-clip |flow| envelope
            zoom: {start_s, sr: 16000, flow: float[640], speech: float[640]}},
  voiced_ratio: float,
  predictions: [{model_id, arch, language, classes, probs: float[], top: str, latency_ms}],
  timings: {features_ms, total_ms}
}
```

`glottal.zoom` is a 40 ms window at the loudest voiced frame, at full sample rate, with the matching speech — at whole-clip scale individual glottal pulses are invisible, so the UI needs this to show what the estimate actually is.

- [ ] **Step 1: Write the fixture** — `tests/api/conftest.py`

```python
import json

import pytest
import torch

from ser.models import INPUT_KIND, build_model

CLASSES = ["anger", "happiness", "sadness", "neutral"]


@pytest.fixture
def weights_dir(tmp_path):
    index = []
    for arch in ("scratch_cnn", "mlp"):
        run_id = f"{arch}_de"
        d = tmp_path / run_id
        d.mkdir()
        torch.manual_seed(0)
        torch.save(build_model(arch, len(CLASSES)).state_dict(), d / "model.pt")
        card = dict(id=run_id, arch=arch, language="de", classes=CLASSES, input_kind=INPUT_KIND[arch],
                    scaler={"mean": [0.0] * 73, "std": [1.0] * 73} if arch == "mlp" else {})
        (d / "card.json").write_text(json.dumps(card))
        index.append({k: card[k] for k in ("id", "arch", "language", "classes", "input_kind")}
                     | {"uar": 0.5, "accuracy": 0.5})
    (tmp_path / "index.json").write_text(json.dumps(index))
    return tmp_path
```

The `vowel` fixture from `tests/conftest.py` (Plan 1 Task 2) is already visible here; pytest applies a parent `conftest.py` to sub-directories.

- [ ] **Step 2: Write the failing tests** — `tests/api/test_analysis.py`

```python
import json

import numpy as np
import pytest

from api.analysis import NoVoiceError, analyse
from api.registry import Registry


def _speechlike(vowel, seconds=2):
    return np.tile(vowel[0], seconds)


def test_registry_lists_and_caches(weights_dir):
    reg = Registry(weights_dir)
    assert {m["id"] for m in reg.index} == {"scratch_cnn_de", "mlp_de"}
    assert set(reg.ids_for("de")) == {"mlp_de", "scratch_cnn_de"} and reg.ids_for("fr") == []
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


def test_analyse_rejects_noise(weights_dir):
    rng = np.random.default_rng(0)
    with pytest.raises(NoVoiceError):
        analyse((rng.standard_normal(32000) * 0.05).astype(np.float32), Registry(weights_dir), ["mlp_de"])
```

Run: `pytest tests/api/test_analysis.py -v` — Expected: FAIL on import.

- [ ] **Step 3: Implement `api/registry.py`**

```python
import json
from pathlib import Path

from ser.export import load_exported


class Registry:
    def __init__(self, weights_dir: Path):
        self.dir = Path(weights_dir)
        self.index = json.loads((self.dir / "index.json").read_text())
        self._ids = {m["id"] for m in self.index}
        self._cache = {}

    def get(self, run_id: str):
        if run_id not in self._ids:
            raise KeyError(run_id)
        if run_id not in self._cache:
            self._cache[run_id] = load_exported(self.dir, run_id)
        return self._cache[run_id]

    def ids_for(self, language: str) -> list[str]:
        return [m["id"] for m in self.index if m["language"] == language]
```

- [ ] **Step 4: Implement `api/analysis.py`**

```python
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
```

- [ ] **Step 5: Run** `pytest tests/api/test_analysis.py -v` — Expected: 3 passed.
- [ ] **Step 6: Commit** — `git add api tests && git commit -m "feat(api): model registry and audio analysis"`

---

### Task 3: HTTP routes

**Files:**
- Create: `api/main.py`, `tests/api/test_api.py`

**Interfaces:**
- Produces: ASGI app `api.main:app`. Env: `SER_WEIGHTS_DIR` (default `api/weights`), `ALLOWED_ORIGINS`.
  - `GET /health` → `{"status": "ok", "models": <int>}`
  - `GET /models` → `{"models": <index.json contents>}`
  - `POST /predict` multipart: `audio` (file), `models` (repeated form field, 1–8 ids) → schema from Task 2.
  - Errors, all `{"detail": "<message>"}`: 413 over 10 MB · 422 undecodable / too short / no voice / no models given / more than 8 · 404 unknown model id.

- [ ] **Step 1: Write the failing tests** — `tests/api/test_api.py`

```python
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
    assert client.get("/health").json() == {"status": "ok", "models": 2}
    assert {m["id"] for m in client.get("/models").json()["models"]} == {"scratch_cnn_de", "mlp_de"}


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
```

Run: `pytest tests/api/test_api.py -v` — Expected: FAIL on import.

- [ ] **Step 2: Implement `api/main.py`**

```python
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from api.analysis import NoVoiceError, analyse
from api.decode import DecodeError, decode
from api.registry import Registry

MAX_BYTES = 10 * 1024 * 1024
MAX_MODELS = 8


def create_app() -> FastAPI:
    app = FastAPI(title="Voice Emotion Recognition API")
    registry = Registry(Path(os.environ.get("SER_WEIGHTS_DIR", "api/weights")))
    origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins + ["http://localhost:5173"],
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.get("/health")
    def health():
        return {"status": "ok", "models": len(registry.index)}

    @app.get("/models")
    def models():
        return {"models": registry.index}

    @app.post("/predict")
    async def predict(audio: UploadFile = File(...), models: list[str] = Form(default=[])):
        if not models:
            raise HTTPException(422, "select at least one model")
        if len(models) > MAX_MODELS:
            raise HTTPException(422, f"select at most {MAX_MODELS} models")
        data = await audio.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "audio file is larger than 10 MB")
        for m in models:
            try:
                registry.get(m)
            except KeyError:
                raise HTTPException(404, f"unknown model: {m}")
        try:
            y = await run_in_threadpool(decode, data)
            return await run_in_threadpool(analyse, y, registry, models)
        except (DecodeError, NoVoiceError) as exc:
            raise HTTPException(422, str(exc))

    return app


app = create_app() if os.environ.get("SER_EAGER_APP", "1") == "1" and Path(
    os.environ.get("SER_WEIGHTS_DIR", "api/weights"), "index.json").exists() else None
```

`uvicorn api.main:app` needs `app` at import time, while tests build their own with `create_app()`; the guard keeps `import api.main` from failing in a checkout that has no weights yet.

- [ ] **Step 3: Run** `pytest tests/api -v` — Expected: all pass.
- [ ] **Step 4: Commit** — `git add api tests && git commit -m "feat(api): health, models and predict routes"`

---

### Task 4: Container image and Azure Container Apps deployment

**Files:**
- Create: `api/Dockerfile`, `.dockerignore`, `scripts/deploy_api.sh`

**Interfaces:**
- Consumes: `api/weights/` populated by Plan 1 Task 13.
- Produces: a public HTTPS base URL for the API, recorded in `docs/deployment.md` as `API_URL`.

- [ ] **Step 1: Write `.dockerignore`**

```
*
!pyproject.toml
!ser/
!api/
**/__pycache__
```

- [ ] **Step 2: Write `api/Dockerfile`**

```dockerfile
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY ser ./ser
COPY api ./api

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -e . -r api/requirements.txt

# bake the frozen ResNet-18 backbone and warm numba/librosa caches into the image
ENV TORCH_HOME=/app/.torch NUMBA_CACHE_DIR=/app/.numba
RUN python -c "from torchvision.models import resnet18, ResNet18_Weights; resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)" \
    && python -c "import numpy as np; from ser.features import f0_contour, feature_vector; y=np.random.randn(16000).astype('float32'); feature_vector(y)"

ENV SER_WEIGHTS_DIR=/app/api/weights
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 3: Build and test locally**

```bash
docker build -f api/Dockerfile -t ser-api .
docker run --rm -d -p 8000:8000 --name ser-api ser-api
curl -s localhost:8000/health
curl -s -F audio=@data/raw/emodb/wav/03a01Wa.wav -F models=scratch_cnn_de localhost:8000/predict | python -c "import json,sys; d=json.load(sys.stdin); print(d['predictions'][0]['top'], d['timings'])"
docker stop ser-api
```
Expected: `{"status":"ok","models":30}`, then a predicted label (the clip is anger) and `total_ms` under ~3000.

- [ ] **Step 4: Write `scripts/deploy_api.sh`**

```bash
#!/usr/bin/env bash
# Build the API image in ACR and create or update the Container App. Idempotent.
set -euo pipefail
RG="${RG:-rg-ser-demo}"; LOC="${LOC:-westeurope}"
ACR="${ACR:?set ACR to a globally unique registry name, e.g. serdemo$RANDOM}"
ENVNAME="ser-env"; APP="ser-api"
ORIGINS="${ALLOWED_ORIGINS:-}"
TAG="$(git rev-parse --short HEAD)"

az group create -n "$RG" -l "$LOC" -o none
az acr show -n "$ACR" -g "$RG" -o none 2>/dev/null || az acr create -n "$ACR" -g "$RG" --sku Basic --admin-enabled true -o none
az acr build -r "$ACR" -t "ser-api:$TAG" -f api/Dockerfile . -o none
az containerapp env show -n "$ENVNAME" -g "$RG" -o none 2>/dev/null || az containerapp env create -n "$ENVNAME" -g "$RG" -l "$LOC" -o none

if az containerapp show -n "$APP" -g "$RG" -o none 2>/dev/null; then
  az containerapp update -n "$APP" -g "$RG" --image "$ACR.azurecr.io/ser-api:$TAG" \
    --set-env-vars "ALLOWED_ORIGINS=$ORIGINS" -o none
else
  az containerapp create -n "$APP" -g "$RG" --environment "$ENVNAME" \
    --image "$ACR.azurecr.io/ser-api:$TAG" --registry-server "$ACR.azurecr.io" \
    --registry-username "$ACR" --registry-password "$(az acr credential show -n "$ACR" --query 'passwords[0].value' -o tsv)" \
    --target-port 8000 --ingress external --cpu 2 --memory 4Gi --min-replicas 0 --max-replicas 2 \
    --env-vars "ALLOWED_ORIGINS=$ORIGINS" -o none
fi
echo "https://$(az containerapp show -n "$APP" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)"
```

`chmod +x scripts/deploy_api.sh`

- [ ] **Step 5: Deploy** — this creates billable Azure resources (ACR Basic ≈ $5/month; Container Apps bills only while a replica runs). Confirm with the project owner before the first run.

```bash
az extension add --name containerapp --upgrade -y
ACR=serdemo$RANDOM scripts/deploy_api.sh      # note the ACR name; reuse it on every later run
```
Expected: prints the API URL. `curl -s <API_URL>/health` returns `{"status":"ok","models":30}` (first call may take 10–30 s: cold start).

- [ ] **Step 6: Record** the ACR name and `API_URL` in `docs/deployment.md`, with the redeploy command `ACR=<name> ALLOWED_ORIGINS=<web url> scripts/deploy_api.sh`.

- [ ] **Step 7: Commit** — `git add api .dockerignore scripts docs && git commit -m "feat(api): container image and Azure Container Apps deployment"`

---

### Task 5: Front-end scaffold, design tokens and shell

**Files:**
- Create: `web/package.json`, `web/vite.config.ts`, `web/tsconfig.json`, `web/index.html`, `web/src/main.tsx`, `web/src/App.tsx`, `web/src/styles/index.css`, `web/src/lib/emotions.ts`, `web/src/components/{Glass,Backdrop,Nav}.tsx`, `web/src/test/setup.ts`, `web/src/lib/emotions.test.ts`, placeholder pages `web/src/pages/{Demo,Stats,Compare,About}.tsx`

**Interfaces:**
- Produces:
  - `EMOTIONS: Record<string, {label: string; color: string}>` for the 7 unified labels plus `boredom` and `calm`; `emotionColor(label): string` (falls back to `#94a3b8`).
  - `<Glass className? as?>` — frosted panel; `<Backdrop tint?: string>` — animated gradient blobs, tinted by the winning emotion; `<Nav>`.
  - CSS custom properties: `--bg`, `--glass`, `--glass-border`, `--text`, `--muted`, `--accent`.
  - Routes: `/` Demo, `/stats` Stats, `/compare` Compare, `/about` About.

- [ ] **Step 1: Scaffold**

```bash
npm create vite@latest web -- --template react-ts
cd web
npm i react-router-dom framer-motion recharts
npm i -D tailwindcss @tailwindcss/vite vitest @testing-library/react @testing-library/jest-dom @testing-library/user-event jsdom
rm -rf src/assets src/App.css src/index.css public/vite.svg
```

- [ ] **Step 2: `web/vite.config.ts`**

```ts
/// <reference types="vitest/config" />
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  test: { environment: 'jsdom', setupFiles: './src/test/setup.ts', globals: true },
})
```

`web/src/test/setup.ts`: `import '@testing-library/jest-dom/vitest'`. In `web/package.json` scripts add `"test": "vitest run"` and `"typecheck": "tsc -b"`.

- [ ] **Step 3: Write the failing test** — `web/src/lib/emotions.test.ts`

```ts
import { EMOTIONS, emotionColor } from './emotions'

test('every unified label has a distinct colour', () => {
  const labels = ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral', 'boredom', 'calm']
  expect(Object.keys(EMOTIONS).sort()).toEqual([...labels].sort())
  expect(new Set(labels.map(emotionColor)).size).toBe(labels.length)
})

test('unknown label falls back to slate', () => {
  expect(emotionColor('confusion')).toBe('#94a3b8')
})
```

Run: `npm test` — Expected: FAIL, module not found.

- [ ] **Step 4: `web/src/lib/emotions.ts`**

```ts
export const EMOTIONS: Record<string, { label: string; color: string }> = {
  anger: { label: 'Anger', color: '#f43f5e' },
  disgust: { label: 'Disgust', color: '#84cc16' },
  fear: { label: 'Fear', color: '#a855f7' },
  happiness: { label: 'Happiness', color: '#fbbf24' },
  sadness: { label: 'Sadness', color: '#3b82f6' },
  surprise: { label: 'Surprise', color: '#22d3ee' },
  neutral: { label: 'Neutral', color: '#cbd5e1' },
  boredom: { label: 'Boredom', color: '#a1887f' },
  calm: { label: 'Calm', color: '#2dd4bf' },
}

export const emotionColor = (label: string) => EMOTIONS[label]?.color ?? '#94a3b8'
export const emotionLabel = (label: string) => EMOTIONS[label]?.label ?? label
```

Check these against the dataviz skill's categorical-colour validator on the dark background before moving on; adjust hues it rejects, keeping the emotion associations (anger red, sadness blue, happiness yellow).

- [ ] **Step 5: `web/src/styles/index.css`**

```css
@import 'tailwindcss';

:root {
  --bg: #070a14;
  --glass: rgba(255, 255, 255, 0.06);
  --glass-strong: rgba(255, 255, 255, 0.1);
  --glass-border: rgba(255, 255, 255, 0.14);
  --text: #eef2ff;
  --muted: #9aa4bf;
  --accent: #7c8cff;
  color-scheme: dark;
}

html, body, #root { min-height: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font-family: 'Inter', system-ui, sans-serif; -webkit-font-smoothing: antialiased;
  overflow-x: hidden;
}

.glass {
  background: linear-gradient(135deg, var(--glass-strong), var(--glass));
  border: 1px solid var(--glass-border);
  border-radius: 24px;
  backdrop-filter: blur(22px) saturate(140%);
  -webkit-backdrop-filter: blur(22px) saturate(140%);
  box-shadow: 0 1px 0 rgba(255, 255, 255, 0.12) inset, 0 24px 60px -24px rgba(0, 0, 0, 0.7);
}

.blob { position: absolute; border-radius: 9999px; filter: blur(90px); opacity: 0.55; will-change: transform; }

@keyframes drift-a { 50% { transform: translate(18vw, 12vh) scale(1.25); } }
@keyframes drift-b { 50% { transform: translate(-14vw, -10vh) scale(0.85); } }
@keyframes drift-c { 50% { transform: translate(8vw, -16vh) scale(1.15); } }

@media (prefers-reduced-motion: reduce) {
  .blob { animation: none !important; }
  * { transition-duration: 0.01ms !important; }
}
```

Add to `web/index.html` `<head>`: the Inter font link (`https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap`), `<title>Voice Emotion Lab</title>`, and `<meta name="viewport" content="width=device-width, initial-scale=1" />`.

- [ ] **Step 6: Components**

`web/src/components/Glass.tsx`
```tsx
import type { ElementType, ReactNode } from 'react'

export function Glass({ as: Tag = 'div', className = '', children }:
  { as?: ElementType; className?: string; children: ReactNode }) {
  return <Tag className={`glass p-5 sm:p-6 ${className}`}>{children}</Tag>
}
```

`web/src/components/Backdrop.tsx`
```tsx
export function Backdrop({ tint = '#7c8cff' }: { tint?: string }) {
  return (
    <div aria-hidden className="pointer-events-none fixed inset-0 -z-10 overflow-hidden">
      <div className="blob" style={{ width: '46vw', height: '46vw', left: '-10vw', top: '-12vh',
        background: tint, transition: 'background 1.2s ease', animation: 'drift-a 26s ease-in-out infinite' }} />
      <div className="blob" style={{ width: '40vw', height: '40vw', right: '-8vw', top: '18vh',
        background: '#22d3ee', animation: 'drift-b 32s ease-in-out infinite' }} />
      <div className="blob" style={{ width: '38vw', height: '38vw', left: '28vw', bottom: '-20vh',
        background: '#a855f7', animation: 'drift-c 38s ease-in-out infinite' }} />
      <div className="absolute inset-0" style={{ background: 'radial-gradient(ellipse at center, transparent 0%, var(--bg) 78%)' }} />
    </div>
  )
}
```

`web/src/components/Nav.tsx`
```tsx
import { NavLink } from 'react-router-dom'

const links = [['/', 'Live demo'], ['/stats', 'Model stats'], ['/compare', 'Comparison'], ['/about', 'About']]

export function Nav() {
  return (
    <header className="sticky top-3 z-20 mx-auto mt-3 flex w-[min(1100px,calc(100%-32px))] items-center justify-between gap-3 glass !rounded-full !py-2 px-4">
      <span className="text-sm font-semibold tracking-wide">Voice Emotion Lab</span>
      <nav className="flex gap-1 overflow-x-auto text-sm">
        {links.map(([to, label]) => (
          <NavLink key={to} to={to} end className={({ isActive }) =>
            `whitespace-nowrap rounded-full px-3 py-1.5 transition ${isActive ? 'bg-white/15 text-white' : 'text-[var(--muted)] hover:text-white'}`}>
            {label}
          </NavLink>
        ))}
      </nav>
    </header>
  )
}
```

- [ ] **Step 7: Shell**

`web/src/App.tsx`
```tsx
import { useState } from 'react'
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { Backdrop } from './components/Backdrop'
import { Nav } from './components/Nav'
import About from './pages/About'
import Compare from './pages/Compare'
import Demo from './pages/Demo'
import Stats from './pages/Stats'

export default function App() {
  const [tint, setTint] = useState<string>()
  return (
    <BrowserRouter>
      <Backdrop tint={tint} />
      <Nav />
      <main className="mx-auto w-[min(1100px,calc(100%-32px))] py-8">
        <Routes>
          <Route path="/" element={<Demo onEmotion={setTint} />} />
          <Route path="/stats" element={<Stats />} />
          <Route path="/compare" element={<Compare />} />
          <Route path="/about" element={<About />} />
        </Routes>
      </main>
    </BrowserRouter>
  )
}
```

`web/src/main.tsx` renders `<App />` in `StrictMode` and imports `./styles/index.css`. Each page file for now exports a default component returning `<Glass><h1>…</h1></Glass>` (`Demo` accepts `{ onEmotion }: { onEmotion: (c?: string) => void }`). Add `web/public/staticwebapp.config.json`:

```json
{ "navigationFallback": { "rewrite": "/index.html", "exclude": ["/stats/*", "/assets/*"] } }
```

- [ ] **Step 8: Verify** — `npm test && npm run typecheck && npm run build` all succeed; `npm run dev` shows drifting blobs behind a frosted nav bar, and the four routes switch.
- [ ] **Step 9: Commit** — `git add web && git commit -m "feat(web): scaffold, glass design tokens, shell and routes"`

---

### Task 6: Recorder hook and real-time spectrogram

**Files:**
- Create: `web/src/lib/colormap.ts`, `web/src/lib/colormap.test.ts`, `web/src/hooks/useRecorder.ts`, `web/src/components/LiveSpectrogram.tsx`, `web/src/components/RecordButton.tsx`

**Interfaces:**
- Produces:
  - `colormap(t: number): [number, number, number]` — `t` clamped to 0–1, magma-like; `COLORMAP_LUT: Uint8ClampedArray` (256 × 4 RGBA).
  - `useRecorder(maxSeconds = 8)` → `{ status: 'idle'|'requesting'|'recording'|'denied'|'unsupported', start(): Promise<void>, stop(): void, analyser: AnalyserNode | null, blob: Blob | null, elapsed: number, reset(): void }`. Auto-stops at `maxSeconds`. Disables echo cancellation, noise suppression and auto gain — they distort the prosody the models rely on.
  - `<LiveSpectrogram analyser active />` — scrolling canvas; `<RecordButton status elapsed max analyser onStart onStop />` — button with a level ring.

- [ ] **Step 1: Write the failing test** — `web/src/lib/colormap.test.ts`

```ts
import { COLORMAP_LUT, colormap } from './colormap'

test('runs dark to bright and clamps', () => {
  const lum = ([r, g, b]: number[]) => 0.2126 * r + 0.7152 * g + 0.0722 * b
  expect(lum(colormap(0))).toBeLessThan(15)
  expect(lum(colormap(1))).toBeGreaterThan(200)
  expect(colormap(-5)).toEqual(colormap(0))
  expect(colormap(7)).toEqual(colormap(1))
})

test('luminance is monotonic', () => {
  let prev = -1
  for (let i = 0; i <= 20; i++) {
    const [r, g, b] = colormap(i / 20)
    const l = 0.2126 * r + 0.7152 * g + 0.0722 * b
    expect(l).toBeGreaterThanOrEqual(prev)
    prev = l
  }
})

test('LUT has 256 opaque entries', () => {
  expect(COLORMAP_LUT.length).toBe(1024)
  expect(COLORMAP_LUT[3]).toBe(255)
})
```

- [ ] **Step 2: `web/src/lib/colormap.ts`**

```ts
const STOPS: [number, number, number][] = [
  [4, 5, 18], [48, 18, 96], [122, 30, 126], [196, 60, 110], [247, 120, 80], [253, 190, 110], [252, 250, 210],
]

export function colormap(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t)) * (STOPS.length - 1)
  const i = Math.min(STOPS.length - 2, Math.floor(x))
  const f = x - i
  return [0, 1, 2].map((k) => Math.round(STOPS[i][k] + (STOPS[i + 1][k] - STOPS[i][k]) * f)) as [number, number, number]
}

export const COLORMAP_LUT = (() => {
  const lut = new Uint8ClampedArray(256 * 4)
  for (let i = 0; i < 256; i++) lut.set([...colormap(i / 255), 255], i * 4)
  return lut
})()
```

Run `npm test` — Expected: colormap tests pass.

- [ ] **Step 3: `web/src/hooks/useRecorder.ts`**

```ts
import { useCallback, useEffect, useRef, useState } from 'react'

type Status = 'idle' | 'requesting' | 'recording' | 'denied' | 'unsupported'

const MIME = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus']

export function useRecorder(maxSeconds = 8) {
  const [status, setStatus] = useState<Status>('idle')
  const [blob, setBlob] = useState<Blob | null>(null)
  const [elapsed, setElapsed] = useState(0)
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null)
  const refs = useRef<{ rec?: MediaRecorder; ctx?: AudioContext; stream?: MediaStream; timer?: number }>({})

  const cleanup = useCallback(() => {
    const r = refs.current
    window.clearInterval(r.timer)
    r.stream?.getTracks().forEach((t) => t.stop())
    r.ctx?.close()
    refs.current = {}
    setAnalyser(null)
  }, [])

  const stop = useCallback(() => {
    if (refs.current.rec?.state === 'recording') refs.current.rec.stop()
  }, [])

  const start = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') return setStatus('unsupported')
    setStatus('requesting'); setBlob(null); setElapsed(0)
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
      })
    } catch { return setStatus('denied') }

    const ctx = new AudioContext()
    const node = ctx.createAnalyser()
    node.fftSize = 2048
    node.smoothingTimeConstant = 0
    node.minDecibels = -95
    node.maxDecibels = -20
    ctx.createMediaStreamSource(stream).connect(node)

    const mimeType = MIME.find((m) => MediaRecorder.isTypeSupported(m))
    const rec = new MediaRecorder(stream, mimeType ? { mimeType } : undefined)
    const chunks: BlobPart[] = []
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data)
    rec.onstop = () => { setBlob(new Blob(chunks, { type: rec.mimeType })); setStatus('idle'); cleanup() }

    const t0 = performance.now()
    const timer = window.setInterval(() => {
      const s = (performance.now() - t0) / 1000
      setElapsed(s)
      if (s >= maxSeconds) stop()
    }, 100)

    refs.current = { rec, ctx, stream, timer }
    setAnalyser(node)
    rec.start()
    setStatus('recording')
  }, [cleanup, maxSeconds, stop])

  useEffect(() => cleanup, [cleanup])

  return { status, start, stop, analyser, blob, elapsed, reset: () => setBlob(null) }
}
```

- [ ] **Step 4: `web/src/components/LiveSpectrogram.tsx`**

Each animation frame the canvas is shifted left by `STEP` pixels and one new column is painted from the analyser's current FFT, rows mapped on a mel-like scale up to 8 kHz so the picture resembles the model's input. When idle it shows a slow synthetic shimmer so the panel never looks dead.

```tsx
import { useEffect, useRef } from 'react'
import { COLORMAP_LUT } from '../lib/colormap'

const STEP = 2
const MAX_HZ = 8000
const mel = (hz: number) => 2595 * Math.log10(1 + hz / 700)
const invMel = (m: number) => 700 * (10 ** (m / 2595) - 1)

export function LiveSpectrogram({ analyser, active }: { analyser: AnalyserNode | null; active: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = ref.current!
    const ctx = canvas.getContext('2d', { willReadFrequently: false })!
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    const resize = () => {
      canvas.width = Math.round(canvas.clientWidth * dpr)
      canvas.height = Math.round(canvas.clientHeight * dpr)
      ctx.fillStyle = '#04050f'
      ctx.fillRect(0, 0, canvas.width, canvas.height)
    }
    resize()
    const ro = new ResizeObserver(resize)
    ro.observe(canvas)

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const bins = analyser ? new Uint8Array(analyser.frequencyBinCount) : null
    const hzPerBin = analyser ? analyser.context.sampleRate / analyser.fftSize : 1
    let raf = 0
    let tick = 0

    const draw = () => {
      raf = requestAnimationFrame(draw)
      const { width: w, height: h } = canvas
      if (!w || !h) return
      if (reduced && !active) return
      const step = Math.max(1, Math.round(STEP * dpr))
      ctx.drawImage(canvas, -step, 0)
      const col = ctx.createImageData(step, h)
      if (active && analyser && bins) analyser.getByteFrequencyData(bins)
      for (let y = 0; y < h; y++) {
        let v: number
        if (active && bins) {
          const hz = invMel((1 - y / h) * mel(MAX_HZ))
          v = bins[Math.min(bins.length - 1, Math.round(hz / hzPerBin))]
        } else {
          v = 26 + 22 * Math.sin(y / 17 + tick / 40) * Math.sin(tick / 90 + y / 60)
        }
        const o = Math.max(0, Math.min(255, v | 0)) * 4
        for (let x = 0; x < step; x++) col.data.set(COLORMAP_LUT.subarray(o, o + 4), (y * step + x) * 4)
      }
      ctx.putImageData(col, w - step, 0)
      tick++
    }
    raf = requestAnimationFrame(draw)
    return () => { cancelAnimationFrame(raf); ro.disconnect() }
  }, [analyser, active])

  return (
    <div className="relative overflow-hidden rounded-2xl border border-white/10">
      <canvas ref={ref} className="block h-56 w-full sm:h-72" aria-label="Live spectrogram of the microphone signal" role="img" />
      <div className="pointer-events-none absolute inset-y-0 left-0 flex flex-col justify-between p-2 text-[10px] text-white/60">
        <span>8 kHz</span><span>1 kHz</span><span>0</span>
      </div>
      {active && <span className="absolute right-3 top-3 flex items-center gap-2 rounded-full bg-black/40 px-2.5 py-1 text-xs">
        <span className="h-2 w-2 animate-pulse rounded-full bg-rose-500" /> LIVE</span>}
    </div>
  )
}
```

- [ ] **Step 5: `web/src/components/RecordButton.tsx`**

```tsx
import { motion } from 'framer-motion'
import { useEffect, useState } from 'react'

export function RecordButton({ recording, busy, elapsed, max, analyser, onStart, onStop }: {
  recording: boolean; busy: boolean; elapsed: number; max: number
  analyser: AnalyserNode | null; onStart: () => void; onStop: () => void
}) {
  const [level, setLevel] = useState(0)
  useEffect(() => {
    if (!analyser) return setLevel(0)
    const buf = new Uint8Array(analyser.fftSize)
    let raf = 0
    const loop = () => {
      analyser.getByteTimeDomainData(buf)
      let sum = 0
      for (const v of buf) sum += ((v - 128) / 128) ** 2
      setLevel(Math.min(1, Math.sqrt(sum / buf.length) * 4))
      raf = requestAnimationFrame(loop)
    }
    loop()
    return () => cancelAnimationFrame(raf)
  }, [analyser])

  const R = 54, C = 2 * Math.PI * R
  return (
    <div className="relative grid h-36 w-36 place-items-center">
      <motion.div className="absolute inset-0 rounded-full bg-rose-500/30 blur-xl"
        animate={{ scale: recording ? 0.9 + level * 0.9 : 0.8, opacity: recording ? 0.9 : 0.35 }}
        transition={{ type: 'spring', stiffness: 260, damping: 18 }} />
      <svg viewBox="0 0 120 120" className="absolute inset-0 -rotate-90">
        <circle cx="60" cy="60" r={R} fill="none" stroke="rgba(255,255,255,.12)" strokeWidth="4" />
        <circle cx="60" cy="60" r={R} fill="none" stroke="#f43f5e" strokeWidth="4" strokeLinecap="round"
          strokeDasharray={C} strokeDashoffset={C * (1 - Math.min(1, elapsed / max))} />
      </svg>
      <motion.button type="button" disabled={busy} onClick={recording ? onStop : onStart} whileTap={{ scale: 0.94 }}
        aria-label={recording ? 'Stop recording' : 'Start recording'}
        className="relative grid h-24 w-24 place-items-center rounded-full border border-white/25 bg-white/10 backdrop-blur-xl disabled:opacity-50">
        <motion.span className="block bg-rose-500" animate={{ borderRadius: recording ? 8 : 999, width: recording ? 28 : 40, height: recording ? 28 : 40 }} />
      </motion.button>
    </div>
  )
}
```

- [ ] **Step 6: Verify by hand** — temporarily render `LiveSpectrogram` + `RecordButton` wired to `useRecorder` in `Demo.tsx`; `npm run dev`; speak: harmonics scroll right-to-left, the ring fills over 8 s, the glow pulses with loudness, and a whistle shows as a single bright line that moves up when the pitch rises. `npm test && npm run typecheck` pass.
- [ ] **Step 7: Commit** — `git add web && git commit -m "feat(web): recorder hook and real-time spectrogram"`

---

### Task 7: API client and Live Demo page

**Files:**
- Create: `web/src/lib/api.ts`, `web/src/lib/api.test.ts`, `web/src/components/{MelHeatmap,SignalPlot,EmotionBars}.tsx`, `web/.env.example`
- Modify: `web/src/pages/Demo.tsx`

**Interfaces:**
- Produces (in `lib/api.ts`):
  - Types `ModelInfo {id, arch, language, classes, input_kind, uar, accuracy}`, `Prediction {model_id, arch, language, classes, probs, top, latency_ms}`, `Analysis` (Task 2 schema).
  - `API_URL = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'`
  - `wake(onWaiting?: () => void, timeoutMs = 90000): Promise<void>` — polls `/health` every 3 s; calls `onWaiting` if the first attempt does not answer within 2.5 s; rejects with `Error('The model server did not wake up. Try again in a minute.')` on timeout.
  - `getModels(): Promise<ModelInfo[]>`
  - `predict(audio: Blob, models: string[]): Promise<Analysis>` — rejects with `Error(detail)` on non-2xx.
  - `ARCH_LABEL: Record<string,string>`, `LANG_LABEL: Record<string,string>`.
- `<MelHeatmap data />`, `<SignalPlot series={[{values, color, label}]} height? nullable? />`, `<EmotionBars prediction />`.

- [ ] **Step 1: Write the failing tests** — `web/src/lib/api.test.ts`

```ts
import { afterEach, expect, test, vi } from 'vitest'
import { predict, wake } from './api'

afterEach(() => { vi.restoreAllMocks(); vi.useRealTimers() })

test('predict sends one form field per model and returns JSON', async () => {
  const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({ predictions: [] }), { status: 200 }))
  await predict(new Blob(['x'], { type: 'audio/webm' }), ['a', 'b'])
  const body = fetchMock.mock.calls[0][1]!.body as FormData
  expect(body.getAll('models')).toEqual(['a', 'b'])
  expect(body.get('audio')).toBeInstanceOf(Blob)
})

test('predict surfaces the API error detail', async () => {
  vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({ detail: 'no voiced speech detected' }), { status: 422 }))
  await expect(predict(new Blob(['x']), ['a'])).rejects.toThrow('no voiced speech detected')
})

test('wake retries until healthy and reports waiting', async () => {
  vi.useFakeTimers()
  const fetchMock = vi.spyOn(globalThis, 'fetch')
    .mockRejectedValueOnce(new Error('down'))
    .mockResolvedValue(new Response('{"status":"ok"}', { status: 200 }))
  const waiting = vi.fn()
  const p = wake(waiting)
  await vi.advanceTimersByTimeAsync(3500)
  await p
  expect(waiting).toHaveBeenCalledTimes(1)
  expect(fetchMock).toHaveBeenCalledTimes(2)
})
```

- [ ] **Step 2: `web/src/lib/api.ts`**

```ts
export const API_URL: string = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

export type ModelInfo = { id: string; arch: string; language: string; classes: string[]; input_kind: string; uar: number; accuracy: number }
export type Prediction = { model_id: string; arch: string; language: string; classes: string[]; probs: number[]; top: string; latency_ms: number }
export type Analysis = {
  duration_s: number
  mel: { data: number[][]; hop_s: number }
  f0: { data: (number | null)[]; hop_s: number }
  glottal: { envelope: number[]; zoom: { start_s: number; sr: number; flow: number[]; speech: number[] } }
  voiced_ratio: number
  predictions: Prediction[]
  timings: { features_ms: number; total_ms: number }
}

export const ARCH_LABEL: Record<string, string> = {
  scratch_cnn: 'CNN from scratch', resnet_ft: 'Fine-tuned ResNet-18', dilated_cnn: 'Dilated CNN',
  fusion_cnn: 'Fusion CNN (spectrogram + features)', mlp: 'Fully connected', mlp_ovr: 'FC one-vs-rest detectors',
}
export const LANG_LABEL: Record<string, string> = { de: 'German', en: 'English', es: 'Spanish', pt: 'Portuguese', multi: 'Multilingual' }

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

export async function wake(onWaiting?: () => void, timeoutMs = 90000) {
  const deadline = Date.now() + timeoutMs
  let told = false
  while (Date.now() < deadline) {
    const ctrl = new AbortController()
    const timer = setTimeout(() => ctrl.abort(), 2500)
    try {
      const r = await fetch(`${API_URL}/health`, { signal: ctrl.signal })
      if (r.ok) return
    } catch { /* still cold */ } finally { clearTimeout(timer) }
    if (!told) { told = true; onWaiting?.() }
    await sleep(3000)
  }
  throw new Error('The model server did not wake up. Try again in a minute.')
}

export async function getModels(): Promise<ModelInfo[]> {
  const r = await fetch(`${API_URL}/models`)
  if (!r.ok) throw new Error('Could not load the model list.')
  return (await r.json()).models
}

export async function predict(audio: Blob, models: string[]): Promise<Analysis> {
  const form = new FormData()
  form.append('audio', audio, 'recording')
  models.forEach((m) => form.append('models', m))
  const r = await fetch(`${API_URL}/predict`, { method: 'POST', body: form })
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `Request failed (${r.status})`)
  return r.json()
}
```

`web/.env.example`: `VITE_API_URL=http://localhost:8000`. Run `npm test` — Expected: api tests pass.

- [ ] **Step 3: `web/src/components/MelHeatmap.tsx`** — server log-mel painted with the same colour map, revealed left-to-right.

```tsx
import { motion } from 'framer-motion'
import { useEffect, useRef } from 'react'
import { COLORMAP_LUT } from '../lib/colormap'

export function MelHeatmap({ data }: { data: number[][] }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const rows = data.length, cols = data[0]?.length ?? 0
    if (!rows || !cols) return
    const canvas = ref.current!
    canvas.width = cols; canvas.height = rows
    const img = new ImageData(cols, rows)
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const t = Math.max(0, Math.min(255, Math.round(((data[r][c] + 2) / 4.5) * 255)))   // standardised dB, ~[-2, 2.5]
      img.data.set(COLORMAP_LUT.subarray(t * 4, t * 4 + 4), ((rows - 1 - r) * cols + c) * 4)
    }
    canvas.getContext('2d')!.putImageData(img, 0, 0)
  }, [data])
  return (
    <motion.div className="overflow-hidden rounded-xl border border-white/10"
      initial={{ clipPath: 'inset(0 100% 0 0)' }} animate={{ clipPath: 'inset(0 0% 0 0)' }} transition={{ duration: 0.9, ease: 'easeOut' }}>
      <canvas ref={ref} className="block h-40 w-full" style={{ imageRendering: 'pixelated' }}
        role="img" aria-label="Log-mel spectrogram used as model input" />
    </motion.div>
  )
}
```

- [ ] **Step 4: `web/src/components/SignalPlot.tsx`** — SVG line plot whose stroke draws itself in; handles `null` gaps (unvoiced F0).

```tsx
import { motion } from 'framer-motion'

type Series = { values: (number | null)[]; color: string; label: string }

export function SignalPlot({ series, height = 120, min, max }: { series: Series[]; height?: number; min?: number; max?: number }) {
  const W = 600
  const all = series.flatMap((s) => s.values).filter((v): v is number => v != null)
  const lo = min ?? Math.min(...all), hi = max ?? Math.max(...all)
  const path = (values: (number | null)[]) => {
    let d = '', pen = false
    values.forEach((v, i) => {
      if (v == null) { pen = false; return }
      const x = (i / Math.max(1, values.length - 1)) * W
      const y = height - 6 - ((v - lo) / (hi - lo || 1)) * (height - 12)
      d += `${pen ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`
      pen = true
    })
    return d
  }
  return (
    <figure className="m-0">
      <svg viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" className="block w-full" style={{ height }} role="img"
        aria-label={series.map((s) => s.label).join(' and ')}>
        {series.map((s) => (
          <motion.path key={s.label} d={path(s.values)} fill="none" stroke={s.color} strokeWidth={1.8} vectorEffect="non-scaling-stroke"
            initial={{ pathLength: 0 }} animate={{ pathLength: 1 }} transition={{ duration: 1.1, ease: 'easeOut' }} />
        ))}
      </svg>
      <figcaption className="mt-1 flex flex-wrap gap-3 text-xs text-[var(--muted)]">
        {series.map((s) => <span key={s.label} className="flex items-center gap-1.5">
          <span className="h-0.5 w-4 rounded" style={{ background: s.color }} />{s.label}</span>)}
      </figcaption>
    </figure>
  )
}
```

- [ ] **Step 5: `web/src/components/EmotionBars.tsx`**

```tsx
import { motion } from 'framer-motion'
import { ARCH_LABEL, LANG_LABEL, type Prediction } from '../lib/api'
import { emotionColor, emotionLabel } from '../lib/emotions'
import { Glass } from './Glass'

export function EmotionBars({ prediction: p }: { prediction: Prediction }) {
  const order = p.classes.map((c, i) => ({ c, v: p.probs[i] })).sort((a, b) => b.v - a.v)
  return (
    <Glass>
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="m-0 text-sm font-semibold">{ARCH_LABEL[p.arch] ?? p.arch}</h3>
        <span className="text-xs text-[var(--muted)]">{LANG_LABEL[p.language]} · {p.latency_ms} ms</span>
      </div>
      <motion.p className="my-3 text-3xl font-bold" style={{ color: emotionColor(p.top) }}
        initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>{emotionLabel(p.top)}</motion.p>
      <ul className="m-0 grid list-none gap-2 p-0">
        {order.map(({ c, v }, i) => (
          <li key={c} className="grid grid-cols-[84px_1fr_44px] items-center gap-2 text-xs">
            <span className="text-[var(--muted)]">{emotionLabel(c)}</span>
            <span className="h-2 overflow-hidden rounded-full bg-white/10">
              <motion.span className="block h-full rounded-full" style={{ background: emotionColor(c) }}
                initial={{ width: 0 }} animate={{ width: `${v * 100}%` }} transition={{ delay: 0.05 * i, type: 'spring', stiffness: 120, damping: 20 }} />
            </span>
            <span className="text-right tabular-nums">{(v * 100).toFixed(0)}%</span>
          </li>
        ))}
      </ul>
    </Glass>
  )
}
```

- [ ] **Step 6: `web/src/pages/Demo.tsx`**

```tsx
import { AnimatePresence, motion } from 'framer-motion'
import { useEffect, useMemo, useState } from 'react'
import { EmotionBars } from '../components/EmotionBars'
import { Glass } from '../components/Glass'
import { LiveSpectrogram } from '../components/LiveSpectrogram'
import { MelHeatmap } from '../components/MelHeatmap'
import { RecordButton } from '../components/RecordButton'
import { SignalPlot } from '../components/SignalPlot'
import { useRecorder } from '../hooks/useRecorder'
import { ARCH_LABEL, LANG_LABEL, getModels, predict, wake, type Analysis, type ModelInfo } from '../lib/api'
import { emotionColor } from '../lib/emotions'

const MAX_SECONDS = 8
type Phase = 'ready' | 'waking' | 'analysing' | 'done' | 'error'

export default function Demo({ onEmotion }: { onEmotion: (color?: string) => void }) {
  const rec = useRecorder(MAX_SECONDS)
  const [models, setModels] = useState<ModelInfo[]>([])
  const [language, setLanguage] = useState('en')
  const [chosen, setChosen] = useState<string[]>([])
  const [phase, setPhase] = useState<Phase>('ready')
  const [message, setMessage] = useState('')
  const [result, setResult] = useState<Analysis | null>(null)

  useEffect(() => {                                   // warm the server as soon as the page opens
    wake(() => setPhase((p) => (p === 'ready' ? 'waking' : p)))
      .then(getModels).then((m) => { setModels(m); setPhase((p) => (p === 'waking' ? 'ready' : p)) })
      .catch((e: Error) => { setPhase('error'); setMessage(e.message) })
  }, [])

  const available = useMemo(() => models.filter((m) => m.language === language), [models, language])
  useEffect(() => setChosen(available.filter((m) => m.input_kind !== 'feat').map((m) => m.id)), [available])

  const run = async (audio: Blob) => {
    if (!chosen.length) { setPhase('error'); return setMessage('Pick at least one model.') }
    setResult(null); onEmotion(undefined); setPhase('analysing')
    try {
      await wake(() => setPhase('waking'))
      setPhase('analysing')
      const out = await predict(audio, chosen)
      setResult(out); setPhase('done')
      const best = [...out.predictions].sort((a, b) => Math.max(...b.probs) - Math.max(...a.probs))[0]
      onEmotion(emotionColor(best.top))
    } catch (e) { setPhase('error'); setMessage((e as Error).message) }
  }

  useEffect(() => { if (rec.blob) run(rec.blob) }, [rec.blob])      // eslint-disable-line react-hooks/exhaustive-deps

  const recording = rec.status === 'recording'
  const status =
    rec.status === 'denied' ? 'Microphone access was blocked. Allow it in the browser, or upload a file instead.'
    : rec.status === 'unsupported' ? 'This browser cannot record audio. Upload a file instead.'
    : recording ? `Listening… ${rec.elapsed.toFixed(1)} / ${MAX_SECONDS} s`
    : phase === 'waking' ? 'Waking the model server — the first request after a quiet spell takes about 20 seconds.'
    : phase === 'analysing' ? 'Extracting features and running the models…'
    : phase === 'error' ? message
    : 'Press record and say a sentence with feeling.'

  return (
    <div className="grid gap-5">
      <Glass>
        <h1 className="m-0 text-2xl font-bold sm:text-4xl">Hear the emotion in a voice</h1>
        <p className="mt-2 max-w-2xl text-sm text-[var(--muted)]">
          Record a few seconds of speech. You will see its spectrogram live, then an estimated laryngogram and what each network hears.
        </p>
        <div className="mt-5"><LiveSpectrogram analyser={rec.analyser} active={recording} /></div>
        <div className="mt-5 grid items-center gap-5 sm:grid-cols-[auto_1fr]">
          <RecordButton recording={recording} busy={phase === 'analysing' || rec.status === 'requesting'}
            elapsed={rec.elapsed} max={MAX_SECONDS} analyser={rec.analyser} onStart={rec.start} onStop={rec.stop} />
          <div className="grid gap-3">
            <p role="status" aria-live="polite" className={`m-0 text-sm ${phase === 'error' ? 'text-rose-300' : ''}`}>{status}</p>
            <div className="flex flex-wrap gap-2">
              {Object.keys(LANG_LABEL).map((l) => (
                <button key={l} type="button" onClick={() => setLanguage(l)} aria-pressed={language === l}
                  className={`rounded-full border px-3 py-1 text-xs transition ${language === l ? 'border-white/40 bg-white/15' : 'border-white/10 text-[var(--muted)]'}`}>
                  {LANG_LABEL[l]}</button>))}
            </div>
            <div className="flex flex-wrap gap-2">
              {available.map((m) => {
                const on = chosen.includes(m.id)
                return (
                  <button key={m.id} type="button" aria-pressed={on}
                    onClick={() => setChosen(on ? chosen.filter((c) => c !== m.id) : [...chosen, m.id])}
                    className={`rounded-full border px-3 py-1 text-xs transition ${on ? 'border-[var(--accent)] bg-[var(--accent)]/20' : 'border-white/10 text-[var(--muted)]'}`}>
                    {ARCH_LABEL[m.arch] ?? m.arch} · UAR {(m.uar * 100).toFixed(0)}%</button>)
              })}
            </div>
            <label className="text-xs text-[var(--muted)]">or upload audio:{' '}
              <input type="file" accept="audio/*" onChange={(e) => e.target.files?.[0] && run(e.target.files[0])} />
            </label>
          </div>
        </div>
      </Glass>

      <AnimatePresence>
        {result && (
          <motion.div key="result" className="grid gap-5" initial={{ opacity: 0, y: 24 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
            <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-3">
              {result.predictions.map((p) => <EmotionBars key={p.model_id} prediction={p} />)}
            </div>
            <div className="grid gap-5 lg:grid-cols-2">
              <Glass>
                <h2 className="m-0 mb-3 text-sm font-semibold">Log-mel spectrogram — what the CNNs see</h2>
                <MelHeatmap data={result.mel.data} />
                <h2 className="mb-2 mt-5 text-sm font-semibold">Pitch contour (F0)</h2>
                <SignalPlot series={[{ values: result.f0.data, color: '#fbbf24', label: 'F0 (Hz), gaps = unvoiced' }]} height={90} />
              </Glass>
              <Glass>
                <h2 className="m-0 mb-1 text-sm font-semibold">Estimated laryngogram</h2>
                <p className="mb-3 mt-0 text-xs text-[var(--muted)]">
                  Glottal flow estimated from the audio by inverse filtering (IAIF). A real laryngogram needs electrodes on the neck; this is the closest a microphone gets.
                </p>
                <SignalPlot height={150} min={-1} max={1} series={[
                  { values: result.glottal.zoom.speech, color: 'rgba(203,213,225,.55)', label: 'Speech (40 ms)' },
                  { values: result.glottal.zoom.flow, color: '#22d3ee', label: 'Estimated glottal flow' }]} />
                <h2 className="mb-2 mt-5 text-sm font-semibold">Glottal activity over the clip</h2>
                <SignalPlot series={[{ values: result.glottal.envelope, color: '#22d3ee', label: 'Glottal flow envelope' }]} height={70} min={0} max={1} />
                <p className="mb-0 mt-3 text-xs text-[var(--muted)]">
                  {result.duration_s.toFixed(1)} s · {(result.voiced_ratio * 100).toFixed(0)}% voiced · features {result.timings.features_ms.toFixed(0)} ms
                </p>
              </Glass>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
```

- [ ] **Step 7: Verify against a local API** — terminal 1: `uvicorn api.main:app --port 8000`; terminal 2: `cd web && npm run dev`. Record a sentence: status moves listening → analysing → results; bars spring in; the backdrop blob takes the winning emotion's colour; the laryngogram panel shows a smooth pulse train under the jagged speech. Try an upload of a non-audio file: the status line shows "could not decode audio" in red. `npm test && npm run typecheck` pass.
- [ ] **Step 8: Commit** — `git add web && git commit -m "feat(web): live demo page with API client"`

---

### Task 8: Model Stats page

**Files:**
- Create: `web/src/lib/stats.ts`, `web/src/components/{ConfusionMatrix,Metric}.tsx`, `web/src/test/fixtures/stats.ts`, `web/src/pages/Stats.test.tsx`
- Modify: `web/src/pages/Stats.tsx`

**Interfaces:**
- Produces (in `lib/stats.ts`): types `RunSummary {id, arch, language, protocol, speaker_independent, accuracy, uar, macro_f1, params, size_mb, latency_ms}`, `RunStats` (Plan 1 Task 10 per-run schema), `StatsIndex {generated, labels, runs: RunSummary[], cross_lingual: Record<string, {languages: string[]; uar: (number|null)[][]}>}`; `fetchIndex()`, `fetchRun(id)`; `chance(nClasses) = 1 / nClasses`; `pct(x) = (x*100).toFixed(1) + '%'`.
- `<ConfusionMatrix classes matrix />` — row-normalised, cell shade = recall share, raw count as text; `<Metric label value hint? />`.
- Fixtures `INDEX`, `RUN` exported from `web/src/test/fixtures/stats.ts`.

- [ ] **Step 1: Fixtures** — `web/src/test/fixtures/stats.ts`

```ts
import type { RunStats, StatsIndex } from '../../lib/stats'

export const RUN: RunStats = {
  id: 'scratch_cnn_es', arch: 'scratch_cnn', language: 'es', classes: ['anger', 'happiness', 'sadness'],
  protocol: 'cv5', speaker_independent: false, n_train: 800, n_test: 300, train_seconds: 120,
  metrics: { accuracy: 0.7, uar: 0.68, macro_f1: 0.67 },
  per_class: [
    { label: 'anger', precision: 0.8, recall: 0.9, f1: 0.85, support: 100 },
    { label: 'happiness', precision: 0.6, recall: 0.5, f1: 0.55, support: 100 },
    { label: 'sadness', precision: 0.7, recall: 0.64, f1: 0.67, support: 100 },
  ],
  confusion: [[90, 8, 2], [30, 50, 20], [6, 30, 64]],
  params: 1200000, size_mb: 4.8, latency_ms: 9.5,
  history: { epoch: [1, 2], train_loss: [1.1, 0.8], val_loss: [1.0, 0.9], val_uar: [0.4, 0.6] },
}

export const INDEX: StatsIndex = {
  generated: '2026-09-23T10:00:00Z', labels: ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral'],
  runs: [
    { id: 'scratch_cnn_es', arch: 'scratch_cnn', language: 'es', protocol: 'cv5', speaker_independent: false, accuracy: 0.7, uar: 0.68, macro_f1: 0.67, params: 1200000, size_mb: 4.8, latency_ms: 9.5 },
    { id: 'mlp_en', arch: 'mlp', language: 'en', protocol: 'holdout', speaker_independent: true, accuracy: 0.55, uar: 0.52, macro_f1: 0.5, params: 60000, size_mb: 0.3, latency_ms: 0.4 },
  ],
  cross_lingual: { scratch_cnn: { languages: ['en', 'es'], uar: [[0.6, 0.3], [null, 0.68]] } },
}
```

- [ ] **Step 2: Write the failing test** — `web/src/pages/Stats.test.tsx`

```tsx
import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { expect, test, vi } from 'vitest'
import { INDEX, RUN } from '../test/fixtures/stats'
import Stats from './Stats'

vi.mock('../lib/stats', async (orig) => ({
  ...(await orig<typeof import('../lib/stats')>()),
  fetchIndex: vi.fn(async () => INDEX), fetchRun: vi.fn(async () => RUN),
}))

test('shows metrics, the confusion matrix and the speaker-independence caveat', async () => {
  render(<MemoryRouter><Stats /></MemoryRouter>)
  expect(await screen.findByText('68.0%')).toBeInTheDocument()                 // UAR
  expect(screen.getByText(/chance 33.3%/i)).toBeInTheDocument()
  expect(screen.getByRole('table', { name: /confusion matrix/i })).toBeInTheDocument()
  expect(screen.getByText('90')).toBeInTheDocument()
  expect(screen.getByText(/speaker independence is not guaranteed/i)).toBeInTheDocument()
  expect(screen.getByText(/5-fold leave-speakers-out/i)).toBeInTheDocument()
})
```

- [ ] **Step 3: `web/src/lib/stats.ts`**

```ts
export type RunSummary = { id: string; arch: string; language: string; protocol: 'holdout' | 'cv5'; speaker_independent: boolean
  accuracy: number; uar: number; macro_f1: number; params: number; size_mb: number; latency_ms: number }
export type RunStats = {
  id: string; arch: string; language: string; classes: string[]; protocol: 'holdout' | 'cv5'; speaker_independent: boolean
  n_train: number; n_test: number; train_seconds: number
  metrics: { accuracy: number; uar: number; macro_f1: number }
  per_class: { label: string; precision: number; recall: number; f1: number; support: number }[]
  confusion: number[][]; params: number; size_mb: number; latency_ms: number
  history: { epoch: number[]; train_loss: number[]; val_loss: number[]; val_uar: number[] }
}
export type StatsIndex = { generated: string; labels: string[]; runs: RunSummary[]
  cross_lingual: Record<string, { languages: string[]; uar: (number | null)[][] }> }

const get = async <T,>(path: string): Promise<T> => {
  const r = await fetch(path)
  if (!r.ok) throw new Error(`Could not load ${path}`)
  return r.json()
}
export const fetchIndex = () => get<StatsIndex>('/stats/index.json')
export const fetchRun = (id: string) => get<RunStats>(`/stats/${id}.json`)
export const chance = (n: number) => 1 / n
export const pct = (x: number) => `${(x * 100).toFixed(1)}%`
```

- [ ] **Step 4: `web/src/components/Metric.tsx` and `ConfusionMatrix.tsx`**

```tsx
// Metric.tsx
export function Metric({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-2xl border border-white/10 bg-white/5 p-4">
      <div className="text-xs text-[var(--muted)]">{label}</div>
      <div className="mt-1 text-2xl font-bold tabular-nums">{value}</div>
      {hint && <div className="mt-1 text-[11px] text-[var(--muted)]">{hint}</div>}
    </div>
  )
}
```

```tsx
// ConfusionMatrix.tsx
import { emotionLabel } from '../lib/emotions'

export function ConfusionMatrix({ classes, matrix }: { classes: string[]; matrix: number[][] }) {
  return (
    <div className="overflow-x-auto">
      <table aria-label="Confusion matrix, rows are true labels" className="w-full border-separate border-spacing-1 text-xs">
        <thead><tr><th className="text-left font-normal text-[var(--muted)]">true ↓ / predicted →</th>
          {classes.map((c) => <th key={c} scope="col" className="font-medium">{emotionLabel(c)}</th>)}</tr></thead>
        <tbody>{matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1
          return (<tr key={classes[i]}><th scope="row" className="pr-2 text-right font-medium">{emotionLabel(classes[i])}</th>
            {row.map((n, j) => {
              const share = n / total
              return <td key={j} title={`${(share * 100).toFixed(0)}% of true ${classes[i]}`}
                className="rounded-md py-2 text-center tabular-nums"
                style={{ background: `rgba(124,140,255,${0.06 + share * 0.85})`, color: share > 0.55 ? '#0b1020' : 'var(--text)',
                  outline: i === j ? '1px solid rgba(255,255,255,.35)' : undefined }}>{n}</td>
            })}</tr>)
        })}</tbody>
      </table>
    </div>
  )
}
```

A single-hue sequential ramp is used deliberately: the cell encodes a magnitude, not an emotion.

- [ ] **Step 5: `web/src/pages/Stats.tsx`**

```tsx
import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ConfusionMatrix } from '../components/ConfusionMatrix'
import { Glass } from '../components/Glass'
import { Metric } from '../components/Metric'
import { ARCH_LABEL, LANG_LABEL } from '../lib/api'
import { emotionColor, emotionLabel } from '../lib/emotions'
import { chance, fetchIndex, fetchRun, pct, type RunStats, type StatsIndex } from '../lib/stats'

const tooltip = { contentStyle: { background: '#0b1020', border: '1px solid rgba(255,255,255,.15)', borderRadius: 12 } }

export default function Stats() {
  const [index, setIndex] = useState<StatsIndex>()
  const [id, setId] = useState<string>()
  const [run, setRun] = useState<RunStats>()
  const [error, setError] = useState('')

  useEffect(() => { fetchIndex().then((i) => { setIndex(i); setId(i.runs[0]?.id) }).catch((e) => setError(e.message)) }, [])
  useEffect(() => { if (id) fetchRun(id).then(setRun).catch((e) => setError(e.message)) }, [id])

  if (error) return <Glass><p role="alert">{error}</p></Glass>
  if (!index || !run) return <Glass><p>Loading model statistics…</p></Glass>

  const history = run.history.epoch.map((e, i) => ({ epoch: e, train: run.history.train_loss[i], val: run.history.val_loss[i], uar: run.history.val_uar[i] }))
  return (
    <div className="grid gap-5">
      <Glass>
        <h1 className="m-0 text-2xl font-bold">Model statistics</h1>
        <label className="mt-3 block text-sm">Model{' '}
          <select value={id} onChange={(e) => setId(e.target.value)} className="rounded-lg border border-white/15 bg-black/30 px-3 py-1.5">
            {index.runs.map((r) => <option key={r.id} value={r.id}>{ARCH_LABEL[r.arch] ?? r.arch} — {LANG_LABEL[r.language]}</option>)}
          </select></label>
        <p className="mb-0 mt-3 text-xs text-[var(--muted)]">
          {run.protocol === 'cv5' ? 'Evaluated with 5-fold leave-speakers-out cross-validation (few speakers).' : 'Evaluated on held-out test speakers.'}
          {' '}{run.classes.length} classes · {run.n_train} training clips · {run.n_test} test predictions.
        </p>
        {!run.speaker_independent && <p className="mb-0 mt-2 rounded-xl border border-amber-300/30 bg-amber-300/10 p-3 text-xs text-amber-100">
          This corpus does not identify its speakers, so speaker independence is not guaranteed and these scores may be optimistic.</p>}
      </Glass>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <Metric label="Unweighted recall (UAR)" value={pct(run.metrics.uar)} hint={`chance ${pct(chance(run.classes.length))}`} />
        <Metric label="Accuracy" value={pct(run.metrics.accuracy)} />
        <Metric label="Macro F1" value={pct(run.metrics.macro_f1)} />
        <Metric label="Parameters" value={run.params >= 1e6 ? `${(run.params / 1e6).toFixed(2)} M` : `${(run.params / 1e3).toFixed(0)} k`} hint={`${run.size_mb} MB`} />
        <Metric label="CPU latency" value={`${run.latency_ms} ms`} hint="one clip, model only" />
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <Glass><h2 className="m-0 mb-3 text-sm font-semibold">Confusion matrix</h2>
          <ConfusionMatrix classes={run.classes} matrix={run.confusion} /></Glass>
        <Glass><h2 className="m-0 mb-3 text-sm font-semibold">Recall per emotion</h2>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={run.per_class.map((c) => ({ ...c, name: emotionLabel(c.label) }))} layout="vertical" margin={{ left: 12 }}>
              <CartesianGrid stroke="rgba(255,255,255,.08)" horizontal={false} />
              <XAxis type="number" domain={[0, 1]} tickFormatter={(v) => `${v * 100}%`} stroke="#9aa4bf" fontSize={11} />
              <YAxis type="category" dataKey="name" stroke="#9aa4bf" fontSize={11} width={80} />
              <Tooltip {...tooltip} formatter={(v: number) => pct(v)} />
              <Bar dataKey="recall" radius={[0, 6, 6, 0]}>{run.per_class.map((c) => <Cell key={c.label} fill={emotionColor(c.label)} />)}</Bar>
            </BarChart>
          </ResponsiveContainer></Glass>
      </div>

      <Glass><h2 className="m-0 mb-3 text-sm font-semibold">Training curves (deployed model)</h2>
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={history}>
            <CartesianGrid stroke="rgba(255,255,255,.08)" />
            <XAxis dataKey="epoch" stroke="#9aa4bf" fontSize={11} /><YAxis stroke="#9aa4bf" fontSize={11} />
            <Tooltip {...tooltip} /><Legend />
            <Line dataKey="train" name="train loss" stroke="#7c8cff" dot={false} />
            <Line dataKey="val" name="validation loss" stroke="#f43f5e" dot={false} />
            <Line dataKey="uar" name="validation UAR" stroke="#22d3ee" dot={false} />
          </LineChart>
        </ResponsiveContainer></Glass>
    </div>
  )
}
```

- [ ] **Step 6: Run** `npm test && npm run typecheck` — Expected: pass. (Recharts renders nothing in jsdom without a size; the test asserts only text and the table, which is intended.)
- [ ] **Step 7: Commit** — `git add web && git commit -m "feat(web): model statistics page"`

---

### Task 9: Comparison and About pages

**Files:**
- Create: `web/src/pages/Compare.test.tsx`
- Modify: `web/src/pages/Compare.tsx`, `web/src/pages/About.tsx`

**Interfaces:**
- Consumes: `fetchIndex`, `StatsIndex`, fixtures `INDEX`.
- Produces: Compare page with (1) architecture × language UAR grid where each column header states its class count and chance level, (2) UAR vs latency scatter for **one language at a time** (bubble area = parameters), (3) cross-lingual transfer heatmap per architecture with `–` for `null`. About page: method, datasets with licences, the estimated-laryngogram caveat, papers, privacy note.

- [ ] **Step 1: Write the failing test** — `web/src/pages/Compare.test.tsx`

```tsx
import { render, screen, within } from '@testing-library/react'
import { expect, test, vi } from 'vitest'
import { INDEX } from '../test/fixtures/stats'
import Compare from './Compare'

vi.mock('../lib/stats', async (orig) => ({ ...(await orig<typeof import('../lib/stats')>()), fetchIndex: vi.fn(async () => INDEX) }))

test('grid shows UAR per architecture and language, with missing runs dashed', async () => {
  render(<Compare />)
  const grid = await screen.findByRole('table', { name: /uar by architecture and language/i })
  expect(within(grid).getByText('68.0%')).toBeInTheDocument()
  expect(within(grid).getByText('52.0%')).toBeInTheDocument()
  expect(within(grid).getAllByText('–').length).toBeGreaterThan(0)
})

test('flags the non speaker-independent language', async () => {
  render(<Compare />)
  expect(await screen.findByText(/spanish scores are not guaranteed speaker-independent/i)).toBeInTheDocument()
})

test('cross-lingual heatmap renders null as a dash', async () => {
  render(<Compare />)
  const heat = await screen.findByRole('table', { name: /cross-lingual transfer/i })
  expect(within(heat).getByText('30.0%')).toBeInTheDocument()
  expect(within(heat).getByText('–')).toBeInTheDocument()
})
```

- [ ] **Step 2: `web/src/pages/Compare.tsx`**

```tsx
import { useEffect, useMemo, useState } from 'react'
import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { Glass } from '../components/Glass'
import { ARCH_LABEL, LANG_LABEL } from '../lib/api'
import { fetchIndex, pct, type StatsIndex } from '../lib/stats'

const ARCH_COLOR: Record<string, string> = { scratch_cnn: '#7c8cff', resnet_ft: '#22d3ee', dilated_cnn: '#f472b6', fusion_cnn: '#a855f7', mlp: '#fbbf24', mlp_ovr: '#84cc16' }
const shade = (v: number) => ({ background: `rgba(124,140,255,${0.06 + v * 0.85})`, color: v > 0.55 ? '#0b1020' : 'var(--text)' })

export default function Compare() {
  const [index, setIndex] = useState<StatsIndex>()
  const [language, setLanguage] = useState('en')
  const [arch, setArch] = useState('scratch_cnn')
  useEffect(() => { fetchIndex().then(setIndex) }, [])

  const { archs, langs } = useMemo(() => ({
    archs: [...new Set(index?.runs.map((r) => r.arch))], langs: Object.keys(LANG_LABEL).filter((l) => index?.runs.some((r) => r.language === l)),
  }), [index])
  if (!index) return <Glass><p>Loading comparison…</p></Glass>

  const cell = (a: string, l: string) => index.runs.find((r) => r.arch === a && r.language === l)
  const weak = langs.filter((l) => index.runs.some((r) => r.language === l && !r.speaker_independent))
  const cross = index.cross_lingual[arch]

  return (
    <div className="grid gap-5">
      <Glass>
        <h1 className="m-0 text-2xl font-bold">Model comparison</h1>
        <p className="mb-4 mt-2 max-w-3xl text-sm text-[var(--muted)]">
          Unweighted average recall (UAR) on unseen speakers. Languages have different numbers of emotion classes, so compare down a column, not across a row.
        </p>
        <div className="overflow-x-auto">
          <table aria-label="UAR by architecture and language" className="w-full border-separate border-spacing-1 text-sm">
            <thead><tr><th />{langs.map((l) => <th key={l} scope="col" className="font-medium">{LANG_LABEL[l]}</th>)}</tr></thead>
            <tbody>{archs.map((a) => (
              <tr key={a}><th scope="row" className="whitespace-nowrap pr-3 text-right font-medium">{ARCH_LABEL[a] ?? a}</th>
                {langs.map((l) => { const r = cell(a, l); return (
                  <td key={l} className="rounded-lg py-2.5 text-center tabular-nums" style={r ? shade(r.uar) : undefined}>{r ? pct(r.uar) : '–'}</td>) })}</tr>))}
            </tbody>
          </table>
        </div>
        {weak.map((l) => <p key={l} className="mb-0 mt-3 text-xs text-amber-100">
          {LANG_LABEL[l]} scores are not guaranteed speaker-independent: the corpus does not identify its speakers.</p>)}
      </Glass>

      <Glass>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="m-0 text-sm font-semibold">Accuracy against speed — {LANG_LABEL[language]}</h2>
          <select aria-label="Language" value={language} onChange={(e) => setLanguage(e.target.value)} className="rounded-lg border border-white/15 bg-black/30 px-3 py-1.5 text-sm">
            {langs.map((l) => <option key={l} value={l}>{LANG_LABEL[l]}</option>)}</select>
        </div>
        <ResponsiveContainer width="100%" height={300}>
          <ScatterChart margin={{ top: 16, right: 16, bottom: 28, left: 8 }}>
            <CartesianGrid stroke="rgba(255,255,255,.08)" />
            <XAxis type="number" dataKey="latency_ms" name="CPU latency" unit=" ms" scale="log" domain={['auto', 'auto']} stroke="#9aa4bf" fontSize={11}
              label={{ value: 'CPU latency per clip (log scale)', position: 'insideBottom', offset: -14, fill: '#9aa4bf', fontSize: 11 }} />
            <YAxis type="number" dataKey="uar" name="UAR" domain={[0, 1]} tickFormatter={(v) => `${v * 100}%`} stroke="#9aa4bf" fontSize={11} />
            <ZAxis type="number" dataKey="params" range={[80, 900]} name="parameters" />
            <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={{ background: '#0b1020', border: '1px solid rgba(255,255,255,.15)', borderRadius: 12 }}
              formatter={(v: number, n: string) => (n === 'UAR' ? pct(v) : n === 'parameters' ? v.toLocaleString() : v)} />
            {archs.map((a) => <Scatter key={a} name={ARCH_LABEL[a] ?? a} fill={ARCH_COLOR[a] ?? '#94a3b8'}
              data={index.runs.filter((r) => r.arch === a && r.language === language)} />)}
          </ScatterChart>
        </ResponsiveContainer>
        <ul className="m-0 flex list-none flex-wrap gap-3 p-0 text-xs text-[var(--muted)]">
          {archs.map((a) => <li key={a} className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full" style={{ background: ARCH_COLOR[a] }} />{ARCH_LABEL[a] ?? a}</li>)}
          <li>· bubble area = parameter count</li></ul>
      </Glass>

      {cross && <Glass>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="m-0 text-sm font-semibold">Cross-lingual transfer — train on the row, test on the column</h2>
          <select aria-label="Architecture" value={arch} onChange={(e) => setArch(e.target.value)} className="rounded-lg border border-white/15 bg-black/30 px-3 py-1.5 text-sm">
            {Object.keys(index.cross_lingual).map((a) => <option key={a} value={a}>{ARCH_LABEL[a] ?? a}</option>)}</select>
        </div>
        <div className="mt-3 overflow-x-auto">
          <table aria-label="Cross-lingual transfer UAR" className="w-full border-separate border-spacing-1 text-sm">
            <thead><tr><th />{cross.languages.map((l) => <th key={l} scope="col" className="font-medium">{LANG_LABEL[l]}</th>)}</tr></thead>
            <tbody>{cross.uar.map((row, i) => (
              <tr key={cross.languages[i]}><th scope="row" className="pr-3 text-right font-medium">{LANG_LABEL[cross.languages[i]]}</th>
                {row.map((v, j) => <td key={j} className="rounded-lg py-2.5 text-center tabular-nums" style={v == null ? undefined : shade(v)}>{v == null ? '–' : pct(v)}</td>)}</tr>))}
            </tbody>
          </table>
        </div>
        <p className="mb-0 mt-3 text-xs text-[var(--muted)]">Scored only on the emotions both languages share. The diagonal uses the deployed model on its own held-out speakers, so it can differ slightly from the cross-validated headline figure.</p>
      </Glass>}
    </div>
  )
}
```

- [ ] **Step 3: `web/src/pages/About.tsx`** — static content in `Glass` sections. Write it from `docs/datasets.md` and `docs/papers.md`, with these exact sections and facts:
  1. **How it works** — microphone → 16 kHz → log-mel spectrogram (64 bands, 25 ms / 10 ms) → CNNs; and → 73 handcrafted features → fully connected networks.
  2. **About the laryngogram** — "A laryngograph measures vocal-fold contact with electrodes on the neck. A browser cannot do that, so this app estimates the glottal flow from the audio by iterative adaptive inverse filtering (IAIF). It is an estimate, not a measurement."
  3. **Datasets** — table: EmoDB (German, 535 clips, 10 speakers, citation required), RAVDESS (English, 1,440, CC BY-NC-SA 4.0), CREMA-D (English, 7,442, ODbL), MESD (Mexican Spanish, ~1,150, CC BY 4.0, no speaker ids), emoUERJ (Brazilian Portuguese, 377, CC BY 4.0, 4 emotions).
  4. **Why the numbers look lower than some papers** — speaker-independent evaluation; the 99.89 % TESS figure comes from a two-speaker corpus.
  5. **Papers** — the two inspiration papers with links, and Burkhardt et al. 2005 for EmoDB.
  6. **Does the estimate hold up?** — read `/stats/egg_validation.json` (Plan 1 Task 12) with a `useEffect` fetch and show, when present: files compared, median relative F0 error, gross F0 error rate and median waveform correlation (each via `pct`), under the sentence "EmoDB ships real laryngograph recordings. We ran our estimator on the audio channel and compared it with the measured signal." Render nothing if the file is missing.
  7. **Privacy** — "Your recording is sent to the model server, analysed in memory and discarded. Nothing is stored."

```tsx
import { Glass } from '../components/Glass'

const DATASETS = [
  ['EmoDB', 'German', '535', '10 speakers', 'Citation required (Burkhardt et al., 2005)'],
  ['RAVDESS', 'English', '1,440', '24 speakers', 'CC BY-NC-SA 4.0'],
  ['CREMA-D', 'English', '7,442', '91 speakers', 'ODbL'],
  ['MESD', 'Spanish (Mexico)', '~1,150', 'speakers not identified', 'CC BY 4.0'],
  ['emoUERJ', 'Portuguese (Brazil)', '377', '8 speakers · 4 emotions', 'CC BY 4.0'],
]

export default function About() {
  return (
    <div className="grid gap-5 text-sm leading-relaxed">
      <Glass><h1 className="m-0 text-2xl font-bold">About this project</h1>
        <p>Your voice is resampled to 16 kHz and turned into a log-mel spectrogram (64 bands, 25 ms windows every 10 ms). Convolutional networks read that image. In parallel, 73 handcrafted descriptors — pitch, jitter, shimmer, energy, MFCC statistics and glottal measures — feed the fully connected networks.</p></Glass>
      <Glass><h2 className="m-0 text-base font-semibold">About the laryngogram</h2>
        <p className="mb-0">A laryngograph measures vocal-fold contact with electrodes on the neck. A browser cannot do that, so this app estimates the glottal flow from the audio by iterative adaptive inverse filtering (IAIF). It is an estimate, not a measurement.</p></Glass>
      <Glass><h2 className="m-0 mb-3 text-base font-semibold">Datasets</h2>
        <div className="overflow-x-auto"><table className="w-full text-left text-xs">
          <thead className="text-[var(--muted)]"><tr><th>Corpus</th><th>Language</th><th>Clips</th><th>Speakers</th><th>Licence</th></tr></thead>
          <tbody>{DATASETS.map((r) => <tr key={r[0]} className="border-t border-white/10">{r.map((c, i) => <td key={i} className="py-2 pr-3">{c}</td>)}</tr>)}</tbody>
        </table></div></Glass>
      <Glass><h2 className="m-0 text-base font-semibold">Why the numbers look lower than some papers</h2>
        <p className="mb-0">Every score here is measured on speakers the model never heard. Figures near 100 % in the literature usually come from corpora with two speakers and random splits, where a network can memorise voices instead of emotions.</p></Glass>
      <Glass><h2 className="m-0 text-base font-semibold">Papers</h2>
        <ul className="mb-0 pl-5">
          <li><a className="underline" href="https://www.nature.com/articles/s41598-026-54784-7">Mengist et al., Scientific Reports (2026)</a> — spectrogram and local-feature CNN.</li>
          <li><a className="underline" href="https://doi.org/10.1016/j.procs.2025.04.624">Sareen &amp; Seeja, Procedia Computer Science (2025)</a> — mel spectrogram CNN.</li>
          <li>Burkhardt et al., “A Database of German Emotional Speech”, Interspeech 2005.</li></ul></Glass>
      <Glass><h2 className="m-0 text-base font-semibold">Privacy</h2>
        <p className="mb-0">Your recording is sent to the model server, analysed in memory and discarded. Nothing is stored.</p></Glass>
    </div>
  )
}
```

- [ ] **Step 4: Run** `npm test && npm run typecheck && npm run build` — Expected: all pass.
- [ ] **Step 5: Check at 360 px** — in dev tools at 360 × 740, every page scrolls vertically only; tables scroll inside their own container.
- [ ] **Step 6: Commit** — `git add web && git commit -m "feat(web): comparison and about pages"`

---

### Task 10: Private GitHub repository, Static Web Apps deployment, end-to-end check

**Files:**
- Create: `.github/workflows/web.yml`, `README.md`
- Modify: `docs/deployment.md`

**Interfaces:**
- Produces: `REPO_URL`, `WEB_URL`, `API_URL` recorded in `docs/deployment.md` — Plan 3 reads them from there.

- [ ] **Step 1: `README.md`** — project summary, the two live links (filled in Step 6), quick start (`uv venv`, install, `python -m ser.data.download`, `scripts/run_all.sh`, `uvicorn api.main:app`, `cd web && npm run dev`), a pointer to `docs/`, and dataset licences with the EmoDB citation.

- [ ] **Step 2: Create the private repo and push**

```bash
git ls-files | xargs du -ch | tail -1          # sanity: no data/, no reference .pptx, total well under 100 MB
gh repo create jgarcia10/voice-emotion-recognition --private --source . --remote origin --push
```

- [ ] **Step 3: Create the Static Web App and wire secrets**

```bash
az staticwebapp create -n ser-web -g rg-ser-demo -l westeurope --sku Free -o none
gh secret set AZURE_STATIC_WEB_APPS_API_TOKEN --body "$(az staticwebapp secrets list -n ser-web -g rg-ser-demo --query properties.apiKey -o tsv)"
gh variable set VITE_API_URL --body "<API_URL from docs/deployment.md>"
echo "https://$(az staticwebapp show -n ser-web -g rg-ser-demo --query defaultHostname -o tsv)"
```

- [ ] **Step 4: `.github/workflows/web.yml`**

```yaml
name: web
on:
  push:
    branches: [main]
    paths: ['web/**', '.github/workflows/web.yml']
  workflow_dispatch:
jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with: { node-version: 22, cache: npm, cache-dependency-path: web/package-lock.json }
      - run: npm ci
        working-directory: web
      - run: npm test && npm run typecheck
        working-directory: web
      - run: npm run build
        working-directory: web
        env:
          VITE_API_URL: ${{ vars.VITE_API_URL }}
      - uses: Azure/static-web-apps-deploy@v1
        with:
          azure_static_web_apps_api_token: ${{ secrets.AZURE_STATIC_WEB_APPS_API_TOKEN }}
          action: upload
          app_location: web/dist
          skip_app_build: true
```

Commit and push; `gh run watch` until the workflow is green.

- [ ] **Step 5: Allow the web origin on the API**

```bash
ACR=<name from docs/deployment.md> ALLOWED_ORIGINS=<WEB_URL> scripts/deploy_api.sh
```

- [ ] **Step 6: End-to-end check in a real browser** — open `WEB_URL`:
  1. The page shows "Waking the model server…" and then the model chips appear (cold start handled).
  2. Record a sentence: live spectrogram scrolls; results, laryngogram and F0 animate in; backdrop tints.
  3. Upload `data/raw/emodb/wav/03a01Wa.wav` with German selected: the majority of models say Anger.
  4. Stats and Comparison load with the API stopped (they are static).
  5. Browser console has no errors and no CORS failures.
  Record the three URLs in `docs/deployment.md` and `README.md`.

- [ ] **Step 7: Commit and push** — `git add -A && git commit -m "feat: CI deployment to Azure Static Web Apps; deployment notes" && git push`
