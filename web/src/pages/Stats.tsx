import { useEffect, useMemo, useRef, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useSearchParams } from 'react-router-dom'
import { ArchTabs } from '../components/ArchTabs'
import { ConfusionMatrix } from '../components/ConfusionMatrix'
import { Counter } from '../components/Counter'
import { Glass } from '../components/Glass'
import { Metric } from '../components/Metric'
import { Segmented } from '../components/Segmented'
import { ARCH_COLOR, LANG_COLOR } from '../lib/colors'
import { ARCH_LABEL, LANG_LABEL } from '../lib/labels'
import { emotionColor, emotionLabel } from '../lib/emotions'
import { chance, fetchIndex, fetchRun, formatParams, pct, type RunStats, type StatsIndex } from '../lib/stats'

const tooltip = { contentStyle: { background: '#0b1020', border: '1px solid rgba(255,255,255,.15)', borderRadius: 12 } }

const ARCH_KEY = 'ser.stats.arch'
const LANG_KEY = 'ser.stats.language'

function readStored(key: string): string | undefined {
  try { return localStorage.getItem(key) ?? undefined } catch { return undefined }
}
function writeStored(key: string, value: string) {
  try { localStorage.setItem(key, value) } catch { /* storage unavailable, ignore */ }
}

export default function Stats() {
  const [index, setIndex] = useState<StatsIndex>()
  const [arch, setArch] = useState<string>()
  const [language, setLanguage] = useState<string>()
  const [run, setRun] = useState<RunStats>()
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  // The comparison page links here with ?arch=&language=; snapshot them once on mount so they
  // only steer the page's very first default pick, never a later manual switch.
  const [searchParams] = useSearchParams()
  const urlDefaultsRef = useRef<{ arch?: string; language?: string } | undefined>(undefined)
  if (!urlDefaultsRef.current) {
    urlDefaultsRef.current = { arch: searchParams.get('arch') ?? undefined, language: searchParams.get('language') ?? undefined }
  }
  const languageUrlConsumedRef = useRef(false)

  useEffect(() => { fetchIndex().then(setIndex).catch((e) => setError(e.message)) }, [])

  // Architectures present in the index, in first-seen order, each with the languages that have a run.
  const archOptions = useMemo(() => {
    if (!index) return []
    const order: string[] = []
    const languagesByArch = new Map<string, string[]>()
    for (const r of index.runs) {
      if (!languagesByArch.has(r.arch)) { languagesByArch.set(r.arch, []); order.push(r.arch) }
      const languages = languagesByArch.get(r.arch)!
      if (!languages.includes(r.language)) languages.push(r.language)
    }
    return order.map((a) => ({
      value: a, label: ARCH_LABEL[a] ?? a, count: languagesByArch.get(a)!.length,
      languages: languagesByArch.get(a)!, color: ARCH_COLOR[a],
    }))
  }, [index])

  // Pick the initial architecture once the index loads: the URL's ?arch= wins, then the last
  // persisted choice if it still exists, else the first.
  useEffect(() => {
    if (arch || archOptions.length === 0) return
    const fromUrl = urlDefaultsRef.current?.arch
    const stored = readStored(ARCH_KEY)
    setArch(archOptions.find((o) => o.value === fromUrl)?.value
      ?? archOptions.find((o) => o.value === stored)?.value
      ?? archOptions[0].value)
  }, [archOptions, arch])

  const languageOptions = useMemo(() => {
    const current = archOptions.find((o) => o.value === arch)
    return current ? current.languages.map((l) => ({ value: l, label: LANG_LABEL[l] ?? l, color: LANG_COLOR[l] })) : []
  }, [archOptions, arch])

  // Keep the language valid for the selected architecture. On the very first pick, the URL's
  // ?language= wins; after that (e.g. switching architectures later) prefer the last persisted choice.
  useEffect(() => {
    if (languageOptions.length === 0) return
    if (language && languageOptions.some((o) => o.value === language)) return
    const fromUrl = languageUrlConsumedRef.current ? undefined : urlDefaultsRef.current?.language
    languageUrlConsumedRef.current = true
    const stored = readStored(LANG_KEY)
    setLanguage(languageOptions.find((o) => o.value === fromUrl)?.value
      ?? languageOptions.find((o) => o.value === stored)?.value
      ?? languageOptions[0].value)
  }, [languageOptions, language])

  const id = useMemo(() => index?.runs.find((r) => r.arch === arch && r.language === language)?.id, [index, arch, language])
  useEffect(() => {
    if (!id) return
    let ignore = false
    setLoading(true)
    fetchRun(id)
      .then((r) => { if (!ignore) { setRun(r); setLoading(false) } })
      .catch((e) => { if (!ignore) { setError(e.message); setLoading(false) } })
    return () => { ignore = true }
  }, [id])

  // Switching architecture clears `language` for a moment while it's re-derived for the new
  // arch; mark loading immediately so the previous run is never shown under the new selection.
  const handleArchChange = (value: string) => { setArch(value); setLanguage(undefined); setLoading(true); writeStored(ARCH_KEY, value) }
  const handleLanguageChange = (value: string) => { setLanguage(value); writeStored(LANG_KEY, value) }

  if (error) return <Glass><p role="alert">{error}</p></Glass>
  if (!index || !run) return <Glass><p>Loading model statistics…</p></Glass>

  const history = run.history.epoch.map((e, i) => ({ epoch: e, train: run.history.train_loss[i], val: run.history.val_loss[i], uar: run.history.val_uar[i] }))
  const protocolSentence = run.protocol === 'cv5' ? 'Evaluated with 5-fold leave-speakers-out cross-validation (few speakers).' : 'Evaluated on held-out test speakers.'
  const chancePct = pct(chance(run.classes.length))

  return (
    <div className="grid gap-5">
      <Glass>
        <h1 className="m-0 text-2xl font-bold">Model statistics</h1>

        <div className="mt-4">
          <ArchTabs options={archOptions} value={arch ?? ''} onChange={handleArchChange} ariaLabel="Architecture" />
        </div>
        <div className="mt-3">
          <Segmented options={languageOptions} value={language ?? ''} onChange={handleLanguageChange} ariaLabel="Language" />
        </div>

        {loading ? (
          <p role="status" className="mt-6 text-sm text-[var(--muted)] opacity-50">Loading…</p>
        ) : (
          <div>
            <div className="mt-6 flex flex-wrap items-end gap-6">
              <div>
                <Counter value={run.metrics.uar} format={pct} className="display block text-[56px] font-bold leading-none tabular-nums" />
                <div className="mt-1 text-xs text-[var(--muted)]">{`chance ${chancePct}`}</div>
              </div>
              <div className="grid grid-cols-3 gap-3">
                <Metric label="Accuracy" value={pct(run.metrics.accuracy)} />
                <Metric label="Macro F1" value={pct(run.metrics.macro_f1)} />
                <Metric label="Chance level" value={chancePct} />
              </div>
            </div>

            <p className="mb-0 mt-4 text-xs text-[var(--muted)]">
              {run.classes.length} classes · {protocolSentence} · {run.n_train} training clips · {run.n_test} test predictions.
            </p>
            {!run.speaker_independent && <p className="mb-0 mt-2 rounded-xl border border-amber-300/30 bg-amber-300/10 p-3 text-xs text-amber-100">
              This corpus does not identify its speakers, so speaker independence is not guaranteed and these scores may be optimistic.</p>}
          </div>
        )}
      </Glass>

      {!loading && (
        <>
          <div className="grid max-w-md grid-cols-2 gap-3">
            <Metric label="Parameters" value={formatParams(run.params)} hint={`${run.size_mb} MB`} />
            <Metric label="CPU latency" value={`${run.latency_ms} ms`} hint="one clip, model only" />
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            <Glass><h2 className="m-0 mb-3 text-sm font-semibold">Confusion matrix</h2>
              <ConfusionMatrix classes={run.classes} matrix={run.confusion} /></Glass>
            <Glass><h2 className="m-0 mb-3 text-sm font-semibold">Recall per emotion</h2>
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={run.per_class.map((c) => ({ ...c, name: emotionLabel(c.label) }))} layout="vertical" margin={{ left: 12 }}>
                  <CartesianGrid stroke="rgba(255,255,255,.08)" horizontal={false} />
                  <XAxis type="number" domain={[0, 1]} tickFormatter={(v) => `${v * 100}%`} stroke="#9aa4bf" fontSize={11} />
                  <YAxis type="category" dataKey="name" stroke="#9aa4bf" fontSize={11} width={80} />
                  <Tooltip {...tooltip} formatter={(v) => (typeof v === 'number' ? pct(v) : v)} />
                  <Bar dataKey="recall" radius={[0, 6, 6, 0]}>{run.per_class.map((c) => <Cell key={c.label} fill={emotionColor(c.label)} />)}</Bar>
                </BarChart>
              </ResponsiveContainer></Glass>
          </div>

          <Glass><h2 className="m-0 mb-3 text-sm font-semibold">Training curves (deployed model)</h2>
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={history}>
                <CartesianGrid stroke="rgba(255,255,255,.08)" />
                <XAxis dataKey="epoch" stroke="#9aa4bf" fontSize={11} /><YAxis stroke="#9aa4bf" fontSize={11} />
                <Tooltip {...tooltip} /><Legend />
                <Line dataKey="train" name="train loss" stroke="#7c8cff" dot={false} />
                <Line dataKey="val" name="validation loss" stroke="#f43f5e" dot={false} />
                <Line dataKey="uar" name="validation UAR" stroke="#22d3ee" dot={false} />
              </LineChart>
            </ResponsiveContainer></Glass>
        </>
      )}
    </div>
  )
}
