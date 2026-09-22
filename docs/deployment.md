# API deployment (Azure Container Apps)

REPO_URL: https://github.com/jgarcia10/voice-emotion-recognition
ACR: serdemo30573
API_URL: https://ser-api.nicecliff-60a519e3.westeurope.azurecontainerapps.io
WEB_URL: https://mango-tree-08fd18503.3.azurestaticapps.net

Resource group: `rg-ser-demo` (westeurope), subscription `GoToCloudAI`
(`<subscription id>`). Container Apps environment: `ser-env`. App: `ser-api`
(min replicas 0 — scales to zero, bills only while a replica is running).

## Container image

`api/Dockerfile` builds a CPU-only `python:3.11-slim` image: installs `ffmpeg`/`libsndfile1`,
installs CPU-only torch/torchvision from the PyTorch CPU wheel index, installs the rest of
`api/requirements.txt`, then installs the `ser` package editable, then bakes the frozen ResNet-18
(ImageNet) backbone weights and warms the numba/librosa caches at build time so the first request
isn't slowed by lazy downloads/JIT. `SER_WEIGHTS_DIR=/app/api/weights` and the container serves
`uvicorn api.main:app` on port 8000.

### Pinned versions

`api/requirements.txt` pins the exact numeric-stack and API versions installed in this project's
`.venv` (`uv pip list`), so the image is reproducible instead of picking up whatever the CPU wheel
index or PyPI serve on the day of a rebuild:

| Package | Version |
| --- | --- |
| torch | 2.14.0+cpu |
| torchvision | 0.29.0+cpu |
| numpy | 2.2.6 |
| scipy | 1.17.1 |
| librosa | 0.11.0 |
| soundfile | 0.14.0 |
| scikit-learn | 1.9.1 |
| fastapi | 0.141.1 |
| uvicorn[standard] | 0.53.0 |
| python-multipart | 0.0.32 |
| httpx | 0.28.1 |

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

### Redeploy checklist

After training or evaluation changes (new/updated model weights or stats):

1. Evaluate then export: `python -m ser.evaluate` (writes `web/public/stats/`), then
   `python -m ser.export` (writes `api/weights/`, using those stats for each model's headline
   UAR/accuracy — it fails fast with `run python -m ser.evaluate first` if the stats are missing).
2. Redeploy the API image: `ACR=serdemo30573 ALLOWED_ORIGINS=<web url> scripts/deploy_api.sh`.
3. Push the updated stats and `main`: commit `web/public/stats/` (and any other changed files),
   then push the branch and fast-forward/push `main` so the `web` GitHub Actions workflow picks
   up the new stats and redeploys the static site.

## Web deployment (Azure Static Web Apps) — DEPLOYED

`az staticwebapp create -n ser-web -g rg-ser-demo -l westeurope --sku Free -o none` succeeded on
the first try (Free SKU is available in westeurope for this subscription — no fallback region
needed). Hostname: `mango-tree-08fd18503.3.azurestaticapps.net`.

CI/CD: `.github/workflows/web.yml` deploys `web/dist` via `Azure/static-web-apps-deploy@v1` on
push to `main` (paths `web/**`, the workflow file) or `workflow_dispatch`. Secrets/variables wired
via `gh`:
- `AZURE_STATIC_WEB_APPS_API_TOKEN` (repo secret) ← `az staticwebapp secrets list -n ser-web -g
  rg-ser-demo --query properties.apiKey -o tsv`
- `VITE_API_URL` (repo variable, set via `gh api -X POST .../actions/variables` — this machine's
  `gh` is v2.4.0 and has no `gh variable` subcommand) = the `API_URL` above.

`main` was fast-forwarded to the `feat/ml-pipeline` head and pushed (owner-authorised for this
task) so the workflow's `push: branches: [main]` trigger has something to build. Because that push
created the `main` ref for the first time, GitHub's path filter did not fire on the branch-creation
event, so the first run was started explicitly with `workflow_dispatch` (`ref=main`) — this is one
of the workflow's declared triggers. Run:
https://github.com/jgarcia10/voice-emotion-recognition/actions/runs/35704748390 — `success`
(build+test+typecheck+deploy, ~2 minutes).

### CORS

Redeployed the API with the web origin allow-listed:
```
ACR=serdemo30573 ALLOWED_ORIGINS=https://mango-tree-08fd18503.3.azurestaticapps.net scripts/deploy_api.sh
```
Rebuilt and pushed `ser-api:bb294b7` (same `API_URL`, ACR build ~4m42s), updated the `ser-api`
Container App revision in place with `ALLOWED_ORIGINS` set. `az containerapp revision list`
confirms the new revision (`ser-api--0000001`) is `Healthy`/`Provisioned`.

### End-to-end verification (curl, no browser)

```
curl -s -o /dev/null -w "%{http_code}\n" https://mango-tree-08fd18503.3.azurestaticapps.net/
# 200, body contains <div id="root">

curl -s https://mango-tree-08fd18503.3.azurestaticapps.net/stats/index.json | python3 -c "import json,sys; json.load(sys.stdin)"
# 200, valid JSON (keys: generated, labels, runs, cross_lingual)

curl -s -i -X OPTIONS https://ser-api.nicecliff-60a519e3.westeurope.azurecontainerapps.io/predict \
  -H "Origin: https://mango-tree-08fd18503.3.azurestaticapps.net" \
  -H "Access-Control-Request-Method: POST" \
  -H "Access-Control-Request-Headers: content-type"
# 200, access-control-allow-origin: https://mango-tree-08fd18503.3.azurestaticapps.net

curl -s -i -X POST https://ser-api.nicecliff-60a519e3.westeurope.azurecontainerapps.io/predict \
  -H "Origin: https://mango-tree-08fd18503.3.azurestaticapps.net" \
  -F "audio=@data/raw/emodb/wav/03a01Wa.wav" -F "models=mlp_de"
# 200, access-control-allow-origin header present, predictions[0].top == "anger" (matches the
# clip's true label), cold-start timings.total_ms ~21.6s
```

A real-browser check (recording flow, waking-the-model-server state, live animations, console
free of CORS errors) is left to the owner — outside what a non-browser agent can verify.
