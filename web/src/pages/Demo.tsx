import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import { useEffect, useMemo, useState, type CSSProperties } from 'react'
import { EmotionBars } from '../components/EmotionBars'
import { Glass } from '../components/Glass'
import { LiveSpectrogram } from '../components/LiveSpectrogram'
import { MelHeatmap } from '../components/MelHeatmap'
import { ModelCard } from '../components/ModelCard'
import { RecordButton } from '../components/RecordButton'
import { Segmented } from '../components/Segmented'
import { SignalPlot } from '../components/SignalPlot'
import { useRecorder } from '../hooks/useRecorder'
import { LANG_LABEL, getModels, predict, wake, type Analysis, type ModelInfo } from '../lib/api'
import { LANG_COLOR } from '../lib/colors'
import { emotionColor } from '../lib/emotions'

const MAX_SECONDS = 8
type Phase = 'ready' | 'waking' | 'analysing' | 'done' | 'error'

const LANGUAGE_OPTIONS = Object.keys(LANG_LABEL).map((l) => ({ value: l, label: LANG_LABEL[l], color: LANG_COLOR[l] }))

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
  const cnnModels = useMemo(() => available.filter((m) => m.input_kind !== 'feat'), [available])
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

  const rootStyle = { '--lang-accent': LANG_COLOR[language] ?? '#7c8cff' } as CSSProperties

  return (
    <div className="grid gap-5" style={rootStyle}>
      <Glass>
        <h1 className="m-0 text-2xl font-bold sm:text-4xl">Hear the emotion in a voice</h1>
        <p className="mt-2 max-w-2xl text-sm text-[var(--muted)]">
          Record a few seconds of speech. You will see its spectrogram live, then an estimated laryngogram and what each network hears.
        </p>
        <div className="mt-5"><LiveSpectrogram analyser={rec.analyser} active={recording} /></div>
        <div className="mt-5 grid items-center gap-5 sm:grid-cols-[auto_1fr]">
          <div className="relative grid place-items-center">
            <div aria-hidden className="pointer-events-none absolute inset-0 rounded-full opacity-40 blur-2xl transition-colors"
              style={{ background: 'var(--lang-accent)' }} />
            <RecordButton recording={recording} busy={phase === 'analysing' || rec.status === 'requesting'}
              elapsed={rec.elapsed} max={MAX_SECONDS} analyser={rec.analyser} onStart={rec.start} onStop={rec.stop}
              glowColor={LANG_COLOR[language]} />
          </div>
          <div className="grid gap-4">
            <p role="status" aria-live="polite" className={`m-0 text-sm ${phase === 'error' ? 'text-rose-300' : ''}`}>{status}</p>

            <Segmented ariaLabel="Language" options={LANGUAGE_OPTIONS} value={language} onChange={setLanguage} />

            <div className="grid gap-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-baseline gap-2 text-xs">
                  <span className="font-semibold text-[var(--text)]">Models</span>
                  <span className="text-[var(--muted)]">{chosen.length} of {available.length} selected</span>
                </div>
                <div className="flex gap-3 text-xs">
                  <button type="button" onClick={() => setChosen(available.map((m) => m.id))}
                    className="text-[var(--muted)] underline decoration-dotted underline-offset-2 transition hover:text-[var(--text)]">
                    All
                  </button>
                  <button type="button" disabled={cnnModels.length === 0}
                    onClick={() => setChosen(cnnModels.map((m) => m.id))}
                    title={cnnModels.length === 0 ? 'no CNN for this language yet' : undefined}
                    className="text-[var(--muted)] underline decoration-dotted underline-offset-2 transition hover:text-[var(--text)] disabled:cursor-not-allowed disabled:opacity-40 disabled:no-underline disabled:hover:text-[var(--muted)]">
                    CNNs only
                  </button>
                </div>
              </div>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                <AnimatePresence mode="popLayout" initial={false}>
                  {available.map((m) => (
                    <motion.div key={m.id} layout={!reduceMotion}
                      initial={reduceMotion ? false : { opacity: 0, scale: 0.96 }}
                      animate={{ opacity: 1, scale: 1 }}
                      exit={reduceMotion ? { opacity: 0 } : { opacity: 0, scale: 0.96 }}
                      transition={reduceMotion ? { duration: 0 } : undefined}>
                      <ModelCard model={m} selected={chosen.includes(m.id)}
                        onToggle={() => setChosen(chosen.includes(m.id) ? chosen.filter((c) => c !== m.id) : [...chosen, m.id])} />
                    </motion.div>
                  ))}
                </AnimatePresence>
              </div>
            </div>

            <label className="glass inline-flex w-fit cursor-pointer items-center gap-2 rounded-full px-4 py-2 text-xs text-[var(--muted)] transition hover:text-[var(--text)] focus-within:ring-2 focus-within:ring-[var(--accent)]">
              Upload a clip
              <input type="file" accept="audio/*" className="sr-only" onChange={(e) => {
                const file = e.target.files?.[0]
                e.target.value = ''                       // allow re-selecting the same file
                if (file) run(file)
              }} />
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
