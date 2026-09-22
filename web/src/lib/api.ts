export { ARCH_LABEL, LANG_LABEL } from './labels'

export const API_URL: string = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

export type ModelInfo = { id: string; arch: string; language: string; classes: string[]; input_kind: string; uar: number; accuracy: number; speaker_independent: boolean }
export type Prediction = { model_id: string; arch: string; language: string; classes: string[]; probs: number[]; top: string; latency_ms: number }
export type Analysis = {
  duration_s: number
  mel: { data: number[][]; hop_s: number }
  f0: { data: (number | null)[]; hop_s: number }
  glottal: { envelope: number[]; zoom: { start_s: number; sr: number; flow: number[]; speech: number[] } }
  voiced_ratio: number
  predictions: Prediction[]
  timings: { features_ms: number; total_ms: number }
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

export async function wake(onWaiting?: () => void, timeoutMs = 90000) {
  const deadline = Date.now() + timeoutMs
  let told = false
  while (Date.now() < deadline) {
    const ctrl = new AbortController()
    const timer = setTimeout(() => ctrl.abort(), 2500)
    try {
      const r = await fetch(`${API_URL}/health`, { signal: ctrl.signal })
      if (r.ok) return
    } catch { /* still cold */ } finally { clearTimeout(timer) }
    if (!told) { told = true; onWaiting?.() }
    await sleep(3000)
  }
  throw new Error('The model server did not wake up. Try again in a minute.')
}

export async function getModels(): Promise<ModelInfo[]> {
  const r = await fetch(`${API_URL}/models`)
  if (!r.ok) throw new Error('Could not load the model list.')
  return (await r.json()).models
}

export async function predict(audio: Blob, models: string[]): Promise<Analysis> {
  const form = new FormData()
  form.append('audio', audio, 'recording')
  models.forEach((m) => form.append('models', m))
  const r = await fetch(`${API_URL}/predict`, { method: 'POST', body: form })
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `Request failed (${r.status})`)
  return r.json()
}
