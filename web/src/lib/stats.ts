export type RunSummary = {
  id: string; arch: string; language: string; protocol: 'holdout' | 'cv5'; speaker_independent: boolean
  n_classes: number
  accuracy: number; uar: number; macro_f1: number; params: number; size_mb: number; latency_ms: number
}
export type RunStats = {
  id: string; arch: string; language: string; classes: string[]; protocol: 'holdout' | 'cv5'; speaker_independent: boolean
  n_train: number; n_test: number; train_seconds: number
  metrics: { accuracy: number; uar: number; macro_f1: number }
  per_class: { label: string; precision: number; recall: number; f1: number; support: number }[]
  confusion: number[][]; params: number; size_mb: number; latency_ms: number
  history: { epoch: number[]; train_loss: number[]; val_loss: number[]; val_uar: number[] }
}
export type StatsIndex = {
  generated: string; labels: string[]; runs: RunSummary[]
  cross_lingual: Record<string, { languages: string[]; uar: (number | null)[][] }>
}

const get = async <T,>(path: string): Promise<T> => {
  const r = await fetch(path)
  if (!r.ok) throw new Error(`Could not load ${path}`)
  return r.json()
}
export const fetchIndex = () => get<StatsIndex>('/stats/index.json')
export const fetchRun = (id: string) => get<RunStats>(`/stats/${id}.json`)
export const chance = (n: number) => 1 / n
export const pct = (x: number) => `${(x * 100).toFixed(1)}%`
export const formatParams = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(2)} M` : `${(n / 1e3).toFixed(0)} k`)
