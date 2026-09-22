#!/usr/bin/env bash
# Train every (architecture, language) pair, then evaluate and export. CPU by default;
# set DEVICE=cuda (or another torch device string) for a GPU run.
set -euo pipefail
ARCHS="${ARCHS:-mlp mlp_ovr scratch_cnn dilated_cnn fusion_cnn resnet_ft}"
LANGS="${LANGS:-de en es pt multi}"
PYTHON="${PYTHON:-.venv/bin/python}"
mkdir -p runs/logs
for arch in $ARCHS; do
  for lang in $LANGS; do
    if [ -f "runs/${arch}_${lang}/card.json" ]; then echo "skip ${arch}_${lang}"; continue; fi
    "${PYTHON}" -m ser.train --arch "$arch" --language "$lang" --device "${DEVICE:-cpu}" 2>&1 | tee "runs/logs/${arch}_${lang}.log"
  done
done
"${PYTHON}" -m ser.evaluate
"${PYTHON}" -m ser.export
