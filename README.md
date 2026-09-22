# Voice Emotion Recognition

Speech emotion recognition from short voice clips, in German, English, Spanish and
Portuguese. Two model families run in parallel on every clip: convolutional networks over
a log-mel spectrogram, and fully connected networks over 73 handcrafted acoustic
descriptors (pitch, jitter, shimmer, energy, MFCC statistics, glottal measures). A browser
front end records or accepts an uploaded clip, calls a FastAPI model server, and animates
a live spectrogram, per-model results, an estimated laryngogram and F0 trace.

All audio is 16 kHz mono; evaluation is speaker-independent, with a fixed label order
(`anger, disgust, fear, happiness, sadness, surprise, neutral`) and seed 1337 throughout.

## Links

- Repository: https://github.com/jgarcia10/voice-emotion-recognition
- Live app: https://mango-tree-08fd18503.3.azurestaticapps.net
- API: https://ser-api.nicecliff-60a519e3.westeurope.azurecontainerapps.io

## Quick start

```bash
# Python environment
uv venv --python 3.11 .venv
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[train,dev]"
uv pip install -r api/requirements.txt

# Data: download, build the manifest, cache features
python -m ser.data.download
python -m ser.data.manifest
python -m ser.data.cache

# Train and evaluate all runs (CPU by default; DEVICE=cuda after installing a CUDA torch build)
scripts/run_all.sh

# Validate the estimated laryngogram against EmoDB's measured EGG channel
python -m ser.egg_validation

# Run the API
uvicorn api.main:app --port 8000

# Run the web app
cd web && npm ci && npm run dev
```

### GPU training

`ser.train` picks CUDA automatically when `torch.cuda.is_available()` and falls back to CPU;
`--device` (or `DEVICE=cuda scripts/run_all.sh`, or the `SER_DEVICE` environment variable)
forces one. The CPU wheels from the quick start never see the GPU, so for GPU training
install a CUDA build that matches the driver instead, e.g. for a CUDA 12.4 driver:

```bash
uv pip install --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match "torch==2.6.0" "torchvision==0.21.0"
```

Exported weights are always saved on CPU, so the API image stays CPU-only.

### Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest   # this machine has ROS pytest plugins installed
                                           # system-wide that crash plain pytest — always
                                           # disable plugin autoload
cd web && npm test
```

See `docs/` for more: `docs/datasets.md` (corpora, licences, verified counts),
`docs/results.md` (EGG validation), `docs/deployment.md` (infrastructure and deploy URLs).

## Models

Unweighted average recall (UAR) per architecture and language, from the completed runs
(`web/public/stats/index.json`, 30 runs, all six architectures × five language settings).
The MLPs train on CPU in seconds; the CNN runs were trained on an RTX 4090 (see
"GPU training" below).

| Architecture | German | English | Spanish | Portuguese | Multilingual |
|---|---|---|---|---|---|
| `mlp` (handcrafted features) | 61.7% | 53.3% | 40.7% | 57.0% | 49.0% |
| `mlp_ovr` (one-vs-rest heads) | 66.1% | 54.2% | 43.8% | 58.5% | 47.6% |
| `scratch_cnn` (log-mel spectrogram) | 65.7% | 57.7% | 35.5% | 55.7% | 56.4% |
| `dilated_cnn` (time-dilated log-mel CNN) | 57.8% | 59.1% | 28.2% | 54.9% | 53.1% |
| `fusion_cnn` (log-mel CNN + handcrafted features) | **66.9%** | **62.0%** | **44.3%** | **60.0%** | 54.3% |
| `resnet_ft` (frozen ImageNet ResNet-18, trained head) | 48.1% | 43.4% | 29.5% | 59.4% | 39.9% |

Chance level is 14.3% for the 7-class settings, 16.7% for Spanish (6 classes) and 25% for
Portuguese (4 classes). The two-branch fusion CNN is the best model in every single-language
setting; the spectrogram CNNs beat the feature MLPs on English and multilingual data, where
there are thousands of clips, while the handcrafted-feature MLPs hold up better on the small
Spanish corpus. The frozen ImageNet ResNet-18 head is the weakest family on every language
except Portuguese.

Notes: German, Spanish and Portuguese headline numbers come from 5-fold
speaker-grouped cross-validation (12 or fewer speakers); English and multilingual use a
speaker-independent train/val/test split. Spanish (MESD) has no speaker IDs, so its split
is not guaranteed speaker-independent. Portuguese (emoUERJ) is a 4-class problem
(happiness, anger, sadness, neutral only) and is not comparable to the 7-class languages.

## Datasets & licences

| Language | Corpus | Clips | Speakers | Licence |
|---|---|---|---|---|
| German | EmoDB | 535 | 10 | none stated; citation required (see below) |
| English | RAVDESS | 1,440 | 24 | CC BY-NC-SA 4.0 |
| English | CREMA-D | 7,442 | 91 | ODbL |
| Spanish (Mexico) | MESD | ~1,150 | not identified | CC BY 4.0 |
| Portuguese (Brazil) | emoUERJ | 377 | 8 | CC BY 4.0 |

EmoDB carries no explicit licence, but its authors require the following citation for any
use:

> F. Burkhardt, A. Paeschke, M. Rolfes, W. Sendlmeier, B. Weiss, "A Database of German
> Emotional Speech", Interspeech 2005.

Full corpus details, rejected candidates and per-corpus verified parse counts are in
`docs/datasets.md`.

### Laryngogram: estimated, not measured

The app's laryngogram is an *estimate* of glottal flow, computed from the microphone audio
by iterative adaptive inverse filtering (IAIF) — a browser cannot record a real
electroglottograph (EGG) signal. This estimate was validated against EmoDB's real EGG
recordings (`wav_laryng/`, measured vocal-fold contact on 816 stereo clips); see
`docs/results.md` for the comparison (median F0 relative error ~1%, waveform correlation
~0.53 against real EGG). Anywhere the app shows a laryngogram, treat it as an estimate.
