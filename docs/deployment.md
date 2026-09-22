# API deployment (Azure Container Apps)

REPO_URL: https://github.com/jgarcia10/voice-emotion-recognition
ACR: serdemo30573
API_URL: https://ser-api.nicecliff-60a519e3.westeurope.azurecontainerapps.io

Resource group: `rg-ser-demo` (westeurope), subscription `GoToCloudAI`
(`cf28f582-49ee-4320-afd7-e191ed282d4b`). Container Apps environment: `ser-env`. App: `ser-api`
(min replicas 0 — scales to zero, bills only while a replica is running).

## Container image

`api/Dockerfile` builds a CPU-only `python:3.11-slim` image: installs `ffmpeg`/`libsndfile1`,
installs the `ser` package editable plus `api/requirements.txt`, installs CPU-only torch/torchvision
from the PyTorch CPU wheel index, then bakes the frozen ResNet-18 (ImageNet) backbone weights and
warms the numba/librosa caches at build time so the first request isn't slowed by lazy downloads/JIT.
`SER_WEIGHTS_DIR=/app/api/weights` and the container serves `uvicorn api.main:app` on port 8000.

Image size: 2.18 GB locally (`docker images ser-api`, uncompressed); the ACR-hosted manifest for
`serdemo30573.azurecr.io/ser-api:abf997d` reports `imageSize: 726860548` bytes (~693 MiB,
compressed layer size, via `az acr repository show-manifests -n serdemo30573 --repository ser-api --detail`).

Local build/run verification (this machine has a working Docker daemon, so both cloud build via ACR
and a local build were exercised):

```
docker build -f api/Dockerfile -t ser-api .
docker run --rm -d -p 8000:8000 --name ser-api ser-api
curl -s localhost:8000/health
# {"status":"ok","models":11}
curl -s -F audio=@data/raw/emodb/wav/03a01Wa.wav -F models=scratch_cnn_de localhost:8000/predict | ...
# happiness {'features_ms': 2065.6, 'total_ms': 2523.7}
docker stop ser-api
```

`models` is 11 (not the brief's placeholder 25/30) because only 11 of the 12 planned runs had
finished training with a `card.json` when weights were exported (`scratch_cnn_en` was still
training and `ser.evaluate`/`ser.export` correctly skip runs without a `card.json`).

## Azure Container Apps deployment — DEPLOYED

`az account set --subscription GoToCloudAI`, `az extension add --name containerapp --upgrade -y`,
then `ACR=serdemo30573 scripts/deploy_api.sh` ran end to end: created `rg-ser-demo`, the `serdemo30573`
Basic ACR, built and pushed `ser-api:abf997d` via `az acr build` (image tag = `git rev-parse --short HEAD`
at deploy time), created the `ser-env` Container Apps environment, and created the `ser-api` app
(target port 8000, ingress external, cpu 2, memory 4Gi, min-replicas 0, max-replicas 2). Total run
time ~5 minutes (ACR build ~4m36s + environment/app provisioning).

Printed URL: `https://ser-api.nicecliff-60a519e3.westeurope.azurecontainerapps.io`

### Verification

`GET /health` (polled with retries after deploy for cold start):
```
{"status":"ok","models":11}
```

`POST /predict` with the EmoDB sample clip (`data/raw/emodb/wav/03a01Wa.wav`, true label anger),
`models=mlp_de`:
- First call (cold start, model load on first use): top label `anger`, `timings`:
  `{'features_ms': 21377.8, 'total_ms': 21391.9}` (~21.4 s — first-request cold start, well beyond
  the ~30-60 s budget mentioned in the brief but on the fast side of it).
- Second call (warm): top label `anger`, `timings`: `{'features_ms': 242.3, 'total_ms': 248.2}`.

`mlp_de`'s prediction matches the clip's true label (anger) on both the cold and warm call.

## Redeploy

```
ACR=serdemo30573 ALLOWED_ORIGINS=<web url> scripts/deploy_api.sh
```

This reuses the recorded ACR name, rebuilds the image in ACR from the current `HEAD`, and updates
the `ser-api` Container App in place. Re-run and replace the `API_URL:` line above if the app is
ever recreated under a different name/region.
