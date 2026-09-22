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
