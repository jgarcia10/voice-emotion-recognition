# Inspiration papers

## Mengist et al., Scientific Reports 16 (2026) — s41598-026-54784-7

"A spectrogram and local feature-assisted convolutional neural network for Amharic speech
emotion identification." Open access; full text read.

- Data: own Amharic corpus, 1,650 three-second clips, 5 classes, ~35 speakers, smartphone
  recordings, resampled to 16 kHz. Denoising by spectral subtraction and wavelets;
  augmentation by noise, time-stretch, pitch-shift.
- Two-branch network: 2-D CNN on a 128-band mel-spectrogram (window 1024, hop 512) resized
  to 224×224, and a 1-D CNN on handcrafted "local" features (MFCC, chroma, ZCR, energy,
  pitch); branches concatenated → Dense(128) → Dropout 0.4 → softmax. Adam, lr 7e-4,
  batch 32, early stopping, one speaker-independent split.
- Accuracy: fused 90 %, spectrogram only 79 %, local features only 73 %; BiLSTM 63 %,
  LSTM 58 %, GRU 40 %.
- Layer-level filter counts and kernel sizes are only in figures; not extracted.

## Sareen & Seeja, Procedia Computer Science 258 (2025) 3693–3702 — 10.1016/j.procs.2025.04.624

"Speech Emotion Recognition using Mel Spectrogram and Convolutional Neural Networks."
Publisher page blocked automated access; details below are from the abstract and indexes.

- Mel-spectrogram images (128 × 251 × 1) → CNN with batch-norm, max-pooling and dropout;
  7 classes.
- Accuracy: RAVDESS 70 %, SAVEE 60 %, TESS 99.89 %, combined 87 %.
- Layer counts, kernel sizes and hyper-parameters not verified.

## What this project takes from them

- Mel-spectrogram → CNN as the core pipeline (both papers).
- The value of handcrafted features alongside the spectrogram (Mengist et al.): their
  fused model beats either branch alone by 11+ points.
- **Neither paper uses dilated convolutions.** The dilated CNN here is this project's own
  design and is presented as such.
- A caution: the 99.89 % on TESS comes from a 2-speaker corpus without speaker-independent
  evaluation. This project reports speaker-independent numbers, which will be lower and
  more honest.
