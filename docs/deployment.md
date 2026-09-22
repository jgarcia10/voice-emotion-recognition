# API deployment (Azure Container Apps)

REPO_URL: https://github.com/jgarcia10/voice-emotion-recognition

## Container image

`api/Dockerfile` builds a CPU-only `python:3.11-slim` image: installs `ffmpeg`/`libsndfile1`,
installs the `ser` package editable plus `api/requirements.txt`, installs CPU-only torch/torchvision
from the PyTorch CPU wheel index, then bakes the frozen ResNet-18 (ImageNet) backbone weights and
warms the numba/librosa caches at build time so the first request isn't slowed by lazy downloads/JIT.
`SER_WEIGHTS_DIR=/app/api/weights` and the container serves `uvicorn api.main:app` on port 8000.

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
training and `ser.evaluate`/`ser.export` correctly skip runs without a `card.json`). The predicted
label for the sample EmoDB clip (`03a01Wa.wav`, true label anger) came back `happiness`; that's
consistent with `scratch_cnn_de`'s measured accuracy (~0.60), not a serving bug. `total_ms` (2524 ms)
was comfortably under the ~3000 ms budget.

## Azure Container Apps deployment — BLOCKED

`scripts/deploy_api.sh` (idempotent: creates or updates the resource group, ACR, Container Apps
environment, and the `ser-api` Container App) is written and executable, and
`az extension add --name containerapp --upgrade -y` was run successfully (extension at 1.3.0b5).

Chosen registry name for this deployment (not yet created — see below): `ACR: serdemo30573`

Running the script against the approved subscription failed at the very first step
(`az group create -n rg-ser-demo -l westeurope`):

```
ERROR: (AuthorizationFailed) The client 'juan.garcia@gotocloud.in' with object id
'dd622e42-4c7a-44bc-820f-d2e6baa477d5' does not have authorization to perform action
'Microsoft.Resources/subscriptions/resourcegroups/write' over scope
'/subscriptions/cf28f582-49ee-4320-afd7-e191ed282d4b/resourcegroups/rg-ser-demo' or the scope is
invalid. If access was recently granted, please refresh your credentials.
```

Diagnosis: `az account show` confirms the CLI is logged into the correct subscription
(`GoToCloudAI`, `cf28f582-49ee-4320-afd7-e191ed282d4b`, tenant `gotocloud.ai`) as
`juan.garcia@gotocloud.in`, but `az role assignment list --assignee juan.garcia@gotocloud.in --all`
shows only resource-group-scoped roles on pre-existing resource groups (`IASummit_Demo2`,
`rg-aieducacional`, `rg-myk-dim-dev`, `rg-g2calls`) — no Contributor/Owner at the subscription
scope, and no role assignment on `rg-ser-demo` (which does not exist yet, so it cannot be granted
scoped access to it either). Re-running the command a second time a few minutes later reproduced
the identical error, so this is not a token-propagation delay.

**API_URL: not available — deployment did not run.**

This needs one of, decided by the project owner:
1. Grant `juan.garcia@gotocloud.in` `Contributor` (or `Owner`) at the `GoToCloudAI` subscription
   scope (`cf28f582-49ee-4320-afd7-e191ed282d4b`), or specifically on a pre-created `rg-ser-demo`
   resource group, then re-run `ACR=serdemo30573 scripts/deploy_api.sh`.
2. Have someone with sufficient rights on that subscription create `rg-ser-demo` and grant
   Contributor on it to this identity.
3. Point the deployment at a different subscription this identity already has Contributor/Owner
   on (e.g. `JuanJoseGarciaCardenas`, `dc03a015-6a36-4521-9575-f1f91f3f5ab3`, seen in
   `az account list --all`) — only if the project owner confirms that's acceptable instead of
   `GoToCloudAI`.

## Redeploy (once unblocked)

```
ACR=serdemo30573 ALLOWED_ORIGINS=<web url> scripts/deploy_api.sh
```

This reuses the recorded ACR name, rebuilds the image in ACR from the current `HEAD`, and updates
the `ser-api` Container App in place (min replicas 0, so it scales to zero and bills only while a
replica is running). Once it succeeds, replace the "API_URL: not available" line above with
`API_URL: https://<fqdn printed by the script>` for downstream tasks that parse `^API_URL:`.
