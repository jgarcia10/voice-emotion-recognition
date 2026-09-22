FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY ser ./ser
COPY api ./api

# Install the pinned CPU torch/torchvision build first (exact versions, from the CPU wheel
# index), then the rest of api/requirements.txt (also pinned) BEFORE the editable `ser`
# install. Because those packages are already installed at the exact pinned versions when
# `pip install -e .` runs, pip's resolver treats pyproject's looser "numpy<2.3" etc. as
# already satisfied and leaves them alone — it does not re-resolve or upgrade them. (The
# alternative from the brief, `--no-deps` on `-e .`, was not used because `ser`'s own
# dependencies include packages api/requirements.txt does not pin, e.g. pandas/joblib/tqdm.)
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.14.0+cpu torchvision==0.29.0+cpu \
    && pip install --no-cache-dir -r api/requirements.txt \
    && pip install --no-cache-dir -e .

# bake the frozen ResNet-18 backbone and warm numba/librosa caches into the image
ENV TORCH_HOME=/app/.torch NUMBA_CACHE_DIR=/app/.numba
RUN python -c "from torchvision.models import resnet18, ResNet18_Weights; resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)" \
    && python -c "import numpy as np; from ser.features import f0_contour, feature_vector; y=np.random.randn(16000).astype('float32'); feature_vector(y)"

ENV SER_WEIGHTS_DIR=/app/api/weights
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
