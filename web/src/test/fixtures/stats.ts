import type { RunStats, StatsIndex } from '../../lib/stats'

export const RUN: RunStats = {
  id: 'scratch_cnn_es', arch: 'scratch_cnn', language: 'es', classes: ['anger', 'happiness', 'sadness'],
  protocol: 'cv5', speaker_independent: false, n_train: 800, n_test: 300, train_seconds: 120,
  metrics: { accuracy: 0.7, uar: 0.68, macro_f1: 0.67 },
  per_class: [
    { label: 'anger', precision: 0.8, recall: 0.9, f1: 0.85, support: 100 },
    { label: 'happiness', precision: 0.6, recall: 0.5, f1: 0.55, support: 100 },
    { label: 'sadness', precision: 0.7, recall: 0.64, f1: 0.67, support: 100 },
  ],
  confusion: [[90, 8, 2], [30, 50, 20], [6, 30, 64]],
  params: 1200000, size_mb: 4.8, latency_ms: 9.5,
  history: { epoch: [1, 2], train_loss: [1.1, 0.8], val_loss: [1.0, 0.9], val_uar: [0.4, 0.6] },
}

export const MLP_RUN: RunStats = {
  id: 'mlp_en', arch: 'mlp', language: 'en', classes: ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral'],
  protocol: 'holdout', speaker_independent: true, n_train: 500, n_test: 150, train_seconds: 40,
  metrics: { accuracy: 0.55, uar: 0.52, macro_f1: 0.5 },
  per_class: [
    { label: 'anger', precision: 0.5, recall: 0.5, f1: 0.5, support: 20 },
    { label: 'disgust', precision: 0.5, recall: 0.5, f1: 0.5, support: 20 },
    { label: 'fear', precision: 0.5, recall: 0.5, f1: 0.5, support: 20 },
    { label: 'happiness', precision: 0.5, recall: 0.5, f1: 0.5, support: 20 },
    { label: 'sadness', precision: 0.5, recall: 0.5, f1: 0.5, support: 20 },
    { label: 'surprise', precision: 0.5, recall: 0.5, f1: 0.5, support: 20 },
    { label: 'neutral', precision: 0.55, recall: 0.55, f1: 0.55, support: 30 },
  ],
  confusion: [
    [10, 2, 1, 1, 2, 2, 2],
    [2, 10, 1, 2, 2, 1, 2],
    [1, 1, 10, 2, 2, 2, 2],
    [2, 2, 2, 10, 1, 1, 2],
    [2, 2, 2, 1, 10, 1, 2],
    [2, 1, 2, 2, 1, 10, 2],
    [3, 3, 3, 3, 3, 3, 12],
  ],
  params: 60000, size_mb: 0.3, latency_ms: 0.4,
  history: { epoch: [1, 2], train_loss: [1.8, 1.4], val_loss: [1.9, 1.5], val_uar: [0.3, 0.52] },
}

export const INDEX: StatsIndex = {
  generated: '2026-09-23T10:00:00Z', labels: ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral'],
  runs: [
    { id: 'scratch_cnn_es', arch: 'scratch_cnn', language: 'es', protocol: 'cv5', speaker_independent: false, n_classes: 3, accuracy: 0.7, uar: 0.68, macro_f1: 0.67, params: 1200000, size_mb: 4.8, latency_ms: 9.5 },
    { id: 'mlp_en', arch: 'mlp', language: 'en', protocol: 'holdout', speaker_independent: true, n_classes: 7, accuracy: 0.55, uar: 0.52, macro_f1: 0.5, params: 60000, size_mb: 0.3, latency_ms: 0.4 },
  ],
  cross_lingual: { scratch_cnn: { languages: ['en', 'es'], uar: [[0.6, 0.3], [null, 0.68]] } },
}

// A second Spanish run whose classes are a strict subset of RUN's — exercises the
// heatmap's "union of emotions, dash for a missing cell" behaviour.
export const RUN_ES_B: RunStats = {
  id: 'mlp_es', arch: 'mlp', language: 'es', classes: ['anger', 'happiness'],
  protocol: 'holdout', speaker_independent: true, n_train: 400, n_test: 120, train_seconds: 30,
  metrics: { accuracy: 0.6, uar: 0.58, macro_f1: 0.57 },
  per_class: [
    { label: 'anger', precision: 0.65, recall: 0.7, f1: 0.67, support: 60 },
    { label: 'happiness', precision: 0.5, recall: 0.46, f1: 0.48, support: 60 },
  ],
  confusion: [[42, 18], [26, 34]],
  params: 50000, size_mb: 0.25, latency_ms: 0.3,
  history: { epoch: [1, 2], train_loss: [1.5, 1.1], val_loss: [1.6, 1.2], val_uar: [0.3, 0.58] },
}

export const INDEX_TWO_ES: StatsIndex = {
  generated: '2026-09-24T10:00:00Z', labels: ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral'],
  runs: [
    { id: 'scratch_cnn_es', arch: 'scratch_cnn', language: 'es', protocol: 'cv5', speaker_independent: false, n_classes: 3, accuracy: 0.7, uar: 0.68, macro_f1: 0.67, params: 1200000, size_mb: 4.8, latency_ms: 9.5 },
    { id: 'mlp_es', arch: 'mlp', language: 'es', protocol: 'holdout', speaker_independent: true, n_classes: 2, accuracy: 0.6, uar: 0.58, macro_f1: 0.57, params: 50000, size_mb: 0.25, latency_ms: 0.3 },
  ],
  cross_lingual: {},
}
