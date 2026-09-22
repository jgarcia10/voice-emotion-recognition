import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import { useEffect, useMemo, useState } from 'react'
import { EmotionBars } from '../components/EmotionBars'
import { Glass } from '../components/Glass'
import { LiveSpectrogram } from '../components/LiveSpectrogram'
import { MelHeatmap } from '../components/MelHeatmap'
import { RecordButton } from '../components/RecordButton'
import { SignalPlot } from '../components/SignalPlot'
import { useRecorder } from '../hooks/useRecorder'
import { ARCH_LABEL, LANG_LABEL, getModels, predict, wake, type Analysis, type ModelInfo } from '../lib/api'
import { emotionColor } from '../lib/emotions'

const MAX_SECONDS = 8
type Phase = 'ready' | 'waking' | 'analysing' | 'done' | 'error'

export default function Demo({ onEmotion }: { onEmotion: (color?: string) => void }) {
  const reduceMotion = useReducedMotion()
  const rec = useRecorder(MAX_SECONDS)
  const [models, setModels] = useState<ModelInfo[]>([])
  const [language, setLanguage] = useState('en')
  const [chosen, setChosen] = useState<string[]>([])
  const [phase, setPhase] = useState<Phase>('ready')
  const [message, setMessage] = useState('')
  const [result, setResult] = useState<Analysis | null>(null)

  useEffect(() => {                                   // warm the server as soon as the page opens
    wake(() => setPhase((p) => (p === 'ready' ? 'waking' : p)))
      .then(getModels).then((m) => { setModels(m); setPhase((p) => (p === 'waking' ? 'ready' : p)) })
      .catch((e: Error) => { setPhase('error'); setMessage(e.message) })
  }, [])

  const available = useMemo(() => models.filter((m) => m.language === language), [models, language])
  useEffect(() => {
    const preferred = available.filter((m) => m.input_kind !== 'feat')
    setChosen((preferred.length ? preferred : available).map((m) => m.id))
  }, [available])

  const run = async (audio: Blob) => {
    if (!chosen.length) { setPhase('error'); return setMessage('Pick at least one model.') }
    setResult(null); onEmotion(undefined); setPhase('analysing')
    try {
      await wake(() => setPhase('waking'))
      setPhase('analysing')
      const out = await predict(audio, chosen)
      setResult(out); setPhase('done')
      const best = [...out.predictions].sort((a, b) => Math.max(...b.probs) - Math.max(...a.probs))[0]
      onEmotion(emotionColor(best.top))
    } catch (e) { setPhase('error'); setMessage((e as Error).message) }
  }

  useEffect(() => { if (rec.blob) run(rec.blob) }, [rec.blob])      // eslint-disable-line react-hooks/exhaustive-deps

  const recording = rec.status === 'recording'
  const status =
    rec.status === 'denied' ? 'Microphone access was blocked. Allow it in the browser, or upload a file instead.'
    : rec.status === 'unsupported' ? 'This browser cannot record audio. Upload a file instead.'
    : recording ? `Listening… ${rec.elapsed.toFixed(1)} / ${MAX_SECONDS} s`
    : phase === 'waking' ? 'Waking the model server — the first request after a quiet spell takes about 20 seconds.'
    : phase === 'analysing' ? 'Extracting features and running the models…'
    : phase === 'error' ? message
    : 'Press record and say a sentence with feeling.'

  return (
    <div className="grid gap-5">
      <Glass>
        <h1 className="m-0 text-2xl font-bold sm:text-4xl">Hear the emotion in a voice</h1>
        <p className="mt-2 max-w-2xl text-sm text-[var(--muted)]">
          Record a few seconds of speech. You will see its spectrogram live, then an estimated laryngogram and what each network hears.
        </p>
        <div className="mt-5"><LiveSpectrogram analyser={rec.analyser} active={recording} /></div>
        <div className="mt-5 grid items-center gap-5 sm:grid-cols-[auto_1fr]">
          <RecordButton recording={recording} busy={phase === 'analysing' || rec.status === 'requesting'}
            elapsed={rec.elapsed} max={MAX_SECONDS} analyser={rec.analyser} onStart={rec.start} onStop={rec.stop} />
          <div className="grid gap-3">
            <p role="status" aria-live="polite" className={`m-0 text-sm ${phase === 'error' ? 'text-rose-300' : ''}`}>{status}</p>
            <div className="flex flex-wrap gap-2">
              {Object.keys(LANG_LABEL).map((l) => (
                <button key={l} type="button" onClick={() => setLanguage(l)} aria-pressed={language === l}
                  className={`rounded-full border px-3 py-1 text-xs transition ${language === l ? 'border-white/40 bg-white/15' : 'border-white/10 text-[var(--muted)]'}`}>
                  {LANG_LABEL[l]}</button>))}
            </div>
            <div className="flex flex-wrap gap-2">
              {available.map((m) => {
                const on = chosen.includes(m.id)
                return (
                  <button key={m.id} type="button" aria-pressed={on}
                    onClick={() => setChosen(on ? chosen.filter((c) => c !== m.id) : [...chosen, m.id])}
                    title={m.speaker_independent ? undefined
                      : 'This corpus (e.g. MESD) does not identify its speakers, so the split is not guaranteed speaker-independent — the same voice may appear in both training and test.'}
                    className={`rounded-full border px-3 py-1 text-xs transition ${on ? 'border-[var(--accent)] bg-[var(--accent)]/20' : 'border-white/10 text-[var(--muted)]'}`}>
                    {ARCH_LABEL[m.arch] ?? m.arch} · UAR {(m.uar * 100).toFixed(0)}%
                    {!m.speaker_independent && ' · ⚠ not speaker-independent'}</button>)
              })}
            </div>
            <label className="text-xs text-[var(--muted)]">or upload audio:{' '}
              <input type="file" accept="audio/*" onChange={(e) => e.target.files?.[0] && run(e.target.files[0])} />
            </label>
          </div>
        </div>
      </Glass>

      <AnimatePresence>
        {result && (
          <motion.div key="result" className="grid gap-5" initial={reduceMotion ? false : { opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={reduceMotion ? { duration: 0 } : undefined}>
            <div className="grid gap-5 md:grid-cols-2 lg:grid-cols-3">
              {result.predictions.map((p) => <EmotionBars key={p.model_id} prediction={p} />)}
            </div>
            <div className="grid gap-5 lg:grid-cols-2">
              <Glass>
                <h2 className="m-0 mb-3 text-sm font-semibold">Log-mel spectrogram — what the CNNs see</h2>
                <MelHeatmap data={result.mel.data} />
                <h2 className="mb-2 mt-5 text-sm font-semibold">Pitch contour (F0)</h2>
                <SignalPlot series={[{ values: result.f0.data, color: '#fbbf24', label: 'F0 (Hz), gaps = unvoiced' }]} height={90} />
              </Glass>
              <Glass>
                <h2 className="m-0 mb-1 text-sm font-semibold">Estimated laryngogram</h2>
                <p className="mb-3 mt-0 text-xs text-[var(--muted)]">
                  Glottal flow estimated from the audio by inverse filtering (IAIF). A real laryngogram needs electrodes on the neck; this is the closest a microphone gets.
                </p>
                <SignalPlot height={150} min={-1} max={1} series={[
                  { values: result.glottal.zoom.speech, color: 'rgba(203,213,225,.55)', label: 'Speech (40 ms)' },
                  { values: result.glottal.zoom.flow, color: '#22d3ee', label: 'Estimated glottal flow' }]} />
                <h2 className="mb-2 mt-5 text-sm font-semibold">Glottal activity over the clip</h2>
                <SignalPlot series={[{ values: result.glottal.envelope, color: '#22d3ee', label: 'Glottal flow envelope' }]} height={70} min={0} max={1} />
                <p className="mb-0 mt-3 text-xs text-[var(--muted)]">
                  {result.duration_s.toFixed(1)} s · {(result.voiced_ratio * 100).toFixed(0)}% voiced · features {result.timings.features_ms.toFixed(0)} ms
                </p>
              </Glass>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
