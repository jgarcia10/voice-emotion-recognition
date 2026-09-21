# Voice Emotion Recognition — Design

Date: 2026-09-22
Owner: Juan José García Cárdenas (instructor)

## 1. Goal

Two deliverables:

1. A deployed web application that recognises emotion from a voice recording, backed by
   several model families trained on German, English, Spanish and Portuguese emotional
   speech, with a live demo, per-model statistics and a model comparison.
2. A class presentation, in the visual style of `Garcia_EmPRISE_Talk_vFinal.pptx`, that
   walks through the project and sets the student assignment: the CNN-only version, in
   groups of 3, due **29/09/2026**, handed in as a repository link plus a link to a live
   deployed app with a working CNN demo.

All code lives in one private GitHub repository, `jgarcia10/voice-emotion-recognition`.

Inspiration papers:
- https://www.nature.com/articles/s41598-026-54784-7
- https://www.sciencedirect.com/science/article/pii/S1877050925017284

## 2. Constraints and decisions

| Topic | Decision |
|---|---|
| Inference | Static front-end + Python inference API (not in-browser) |
| Training compute | Local CPU now, small models; GPU phase afterwards for transformer fine-tuning and diffusion |
| Languages | One model per architecture per language, plus one multilingual model per architecture |
| Laryngogram | Estimated from microphone audio by glottal inverse filtering; labelled "estimated" everywhere |
| Front-end | React, glassmorphism, real-time animated spectrogram; the demo must feel live |
| UI and deck language | English |
| Backend hosting | Azure Container Apps, scale-to-zero |
| Front-end hosting | Azure Static Web Apps |

## 3. Repository layout

```
ser/                 Python package
  data/              dataset download, parsing, label mapping, speaker-independent splits
  features/          log-mel, glottal inverse filtering, F0, handcrafted feature vector
  models/            one file per architecture
  train.py           single training entry point (architecture x language)
  evaluate.py        metrics -> JSON for the web app
  export.py          weights + model card -> api/weights/
api/                 FastAPI service + Dockerfile
web/                 Vite + React + TypeScript front-end
deck/                python-pptx builder + generated .pptx
docs/                spec, plan, dataset notes
tests/
```

`ser.features` is imported by both training and the API, so training and serving compute
identical features. The reference talk is git-ignored (personal, ~100 MB).

Weights: exported weights for the small models are committed under `api/weights/`
(a few MB each). Pretrained backbones are downloaded at Docker build time, not committed.

## 4. Data

Corpora: EmoDB (German) plus freely downloadable acted-emotion corpora for English,
Spanish and Portuguese. The exact list, with download URLs and licences, is recorded in
`docs/datasets.md` (section 11 of this spec lists the selection).

Selection rule: a corpus is used only if it can be downloaded by script without a signed
agreement, has discrete emotion labels, and identifies speakers.

Unified label set: `anger, disgust, fear, happiness, sadness, surprise, neutral`.
- Each corpus has a mapping table from its native labels to the unified set.
- Labels outside the set (EmoDB "boredom", RAVDESS "calm") are kept in that language's
  own model only if the corpus is the sole source for the language; they are dropped in
  the multilingual model.
- A language whose corpora lack a class (EmoDB has no "surprise") trains on the classes
  it has; the model card records the class list, and the UI shows only those classes.

Audio is resampled to 16 kHz mono, peak-normalised, and padded or centre-cropped to a
fixed 3 s window for the CNNs.

Splits are **speaker-independent**: speakers are partitioned into train / validation /
test (roughly 70/15/15 by speaker, stratified by sex where known). Corpora with very few
speakers (EmoDB has 10) use leave-speakers-out cross-validation for the reported numbers,
and a final model trained on all-but-test speakers for deployment. The split is
deterministic and saved to disk so every architecture sees the same partition.

## 5. Features

| Feature | Used by | Definition |
|---|---|---|
| Log-mel spectrogram | CNNs, display | 64 mel bands, 25 ms window, 10 ms hop, 16 kHz, dB-scaled, per-utterance standardised |
| Estimated glottal waveform | display, FC features | IAIF inverse filtering on voiced frames |
| F0 contour | display, FC features | pYIN |
| Handcrafted vector | FC networks | mean/std of 13 MFCC + deltas, F0 statistics, jitter, shimmer, HNR, RMS energy, spectral centroid/rolloff/flux, zero-crossing rate, glottal descriptors (NAQ, open-quotient estimate), voiced ratio |

The handcrafted vector is standardised with statistics fitted on the training split and
stored alongside the weights.

## 6. Models

Every architecture is trained once per language and once on the pooled multilingual set.

1. **CNN from scratch** — 4 conv blocks (conv-BN-ReLU-maxpool) on the log-mel image,
   global average pooling, dropout, FC head.
2. **Fine-tuned CNN** — ImageNet ResNet-18, mel replicated to 3 channels, backbone
   frozen, only the new fully connected head is trained.
3. **Dilated CNN** — stacked 2-D convolutions with increasing dilation along time,
   rates 1, 2, 4, 8, 16, 32; no temporal pooling, so the receptive field grows without
   losing resolution. Neither inspiration paper uses dilation (`docs/papers.md`); this is
   the project's own design and is presented as such.
4. **Fully connected networks** on the handcrafted vector — one multi-class MLP, plus six
   one-vs-rest binary MLPs, one per big-six emotion.
5. **Fusion CNN** — two branches after Mengist et al.: the scratch CNN on the spectrogram
   and a fully connected branch on the handcrafted vector, concatenated → Dense(128) →
   Dropout(0.4) → classes.
6. **Transformer (exploration)** — frozen self-supervised speech encoder (wav2vec 2.0 /
   HuBERT / emotion2vec), mean-pooled embeddings cached to disk, small MLP head. Full
   fine-tuning is GPU-phase work.
7. **Diffusion (exploration, GPU phase)** — class-conditional diffusion model over
   log-mel spectrograms, used as data augmentation; reported as the change in the scratch
   CNN's scores with and without synthetic samples.

Training: AdamW, cosine schedule, early stopping on validation unweighted recall,
class-weighted cross-entropy, SpecAugment and random time shift for the CNNs,
fixed seeds.

## 7. Evaluation

Per (architecture, language) run: accuracy, unweighted average recall (UAR), macro-F1,
per-class precision/recall/F1, confusion matrix, parameter count, model size, CPU
inference latency, training time. Also a cross-lingual matrix: each per-language model
evaluated on every other language's test set.

`ser/evaluate.py` writes `web/public/stats/index.json` and one JSON per run. The Stats
and Comparison pages read only these files, so they work without the API.

Laryngogram validation: EmoDB's `wav_laryng/` recordings carry a measured EGG channel.
`ser/egg_validation.py` runs the IAIF estimator on the speech channel and reports F0
agreement and closure-event correlation against the measurement, to
`web/public/stats/egg_validation.json`. The estimator is not tuned against this number.

## 8. API

FastAPI, PyTorch CPU build, one Docker image.

- `GET /health`
- `GET /models` — available (architecture, language) pairs with class lists and headline
  metrics.
- `POST /predict` — multipart audio (webm/ogg/wav) + `language` + `models[]`. Decodes with
  ffmpeg, runs `ser.features`, returns per-model class probabilities, the log-mel matrix,
  the estimated glottal waveform and F0 contour (down-sampled for display), and timings.

Errors: audio shorter than 0.5 s or with no voiced frames returns 422 with a readable
message; unknown model or language returns 404; files above 10 MB are rejected. Models
load lazily and are cached in memory. CORS is restricted to the Static Web App origin and
localhost.

Deployment: image built in Azure Container Registry, run on Azure Container Apps with
min replicas 0, max 2, 2 vCPU / 4 GiB.

## 9. Web app

Vite + React + TypeScript, Tailwind, Framer Motion, deployed to Azure Static Web Apps
from GitHub Actions. Visual language: dark gradient backdrop with slow-moving colour
blobs, frosted-glass panels (backdrop blur, thin light borders), one accent colour per
emotion used consistently across every chart.

Pages:

1. **Live Demo**
   - Microphone capture with the MediaRecorder API; file upload as an alternative.
   - While recording, a real-time scrolling spectrogram rendered on canvas from a Web
     Audio `AnalyserNode`, plus a live waveform and level ring around the record button.
     This runs entirely in the browser, so the screen is alive before any network call.
   - After recording, the server-computed log-mel spectrogram, estimated laryngogram and
     F0 contour animate in; per-model emotion probabilities animate as bars, and the
     winning emotion tints the page glow.
   - Language selector and model multi-select; several models can be run on one clip.
   - While the API cold-starts, the UI shows a "waking the model server" state rather
     than appearing frozen.
2. **Model Stats** — per run: headline metrics, confusion matrix heatmap, per-class bars,
   training curves, model card.
3. **Comparison** — architectures x languages table and charts, accuracy versus size and
   latency, cross-lingual transfer heatmap.
4. **About** — method, datasets and licences, the estimated-laryngogram caveat, papers.

Respects `prefers-reduced-motion`. Works at phone width.

## 10. Presentation

Built with python-pptx into `deck/`, reproducing the reference talk's visual system:
16:9, blank layout with drawn elements, upper-case section tag above the title, footer
line with author and slide number, numbered section-divider slides, method / results /
takeaways rhythm. About 18–22 slides:

title · agenda · why emotion from voice · the big six · datasets · from sound to image
(spectrogram, laryngogram) · CNN from scratch · transfer learning · dilated CNN ·
results · live demo (link + QR) · beyond CNNs (FC, transformer, diffusion) · **the
assignment** (CNN-only scope, groups of 3, due 29/09/2026, deliverables: repository link
and live app link with a working CNN demo) · grading rubric · suggested timeline ·
resources · questions.

The deck uses real numbers and figures from section 7 and the real deployed URL, so it
is built after the app is live.

## 11. Dataset selection

Verified by scripted download on 2026-09-22; full notes in `docs/datasets.md`.

| Language | Corpus | Clips | Speakers | Classes available |
|---|---|---|---|---|
| German | EmoDB | 535 | 10 | big six minus surprise, + neutral, + boredom |
| English | RAVDESS + CREMA-D | 1,440 + 7,442 | 24 + 91 | big six + neutral (surprise from RAVDESS only) |
| Spanish | MESD | ~1,150 | no speaker ids | big six minus surprise, + neutral |
| Portuguese | emoUERJ | 377 | 8 | happiness, anger, sadness, neutral |

No openly downloadable Spanish or Portuguese corpus carries the full big six: the ones
that do (EmoMatchSpanishDB, VERBO) require a request to their authors. Portuguese is
therefore a 4-class problem, and the comparison page groups results by class count
rather than ranking all languages on one axis.

MESD is the one exception to the "identifies speakers" selection rule: it is the only
scriptable Spanish corpus. It is split by pseudo-speaker (voice type × word list) and
every Spanish result is flagged `speaker_independent: false`, in the JSON and in the UI.

## 12. Order of work

1. Data download, label mapping, splits, features (with tests).
2. CNN from scratch, fine-tuned CNN, dilated CNN, FC networks; evaluation JSON.
3. API, Docker image, Container Apps deployment.
4. Web app, Static Web Apps deployment, private GitHub repo pushed.
5. Presentation with real results and links.
6. Frozen-encoder transformer head (CPU).
7. GPU phase: transformer fine-tuning, diffusion augmentation; stats refreshed.

Steps 1–5 are what the 29/09 class needs.

## 13. Testing

- Unit: label mapping per corpus, split has no speaker overlap, feature shapes and
  determinism, glottal/F0 extraction on a synthetic vowel.
- Smoke: one-epoch training on a tiny subset for every architecture.
- API: contract tests for `/models` and `/predict`, including the error cases.
- Front-end: component tests for the stats pages against fixture JSON; type-check and
  build in CI.
- End to end: record-and-predict against the deployed app in a real browser.

## 14. Out of scope

User accounts, storing recordings (audio is processed in memory and discarded),
continuous/streaming emotion tracking, valence-arousal regression.
