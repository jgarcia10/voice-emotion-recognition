#!/usr/bin/env bash
# Train every (architecture, language) pair on CPU, then evaluate and export.
set -euo pipefail
ARCHS="${ARCHS:-mlp mlp_ovr scratch_cnn dilated_cnn fusion_cnn resnet_ft}"
LANGS="${LANGS:-de en es pt multi}"
mkdir -p runs/logs
for arch in $ARCHS; do
  for lang in $LANGS; do
    if [ -f "runs/${arch}_${lang}/card.json" ]; then echo "skip ${arch}_${lang}"; continue; fi
    python -m ser.train --arch "$arch" --language "$lang" 2>&1 | tee "runs/logs/${arch}_${lang}.log"
  done
done
python -m ser.evaluate
python -m ser.export
