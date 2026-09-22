import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ConfusionMatrix } from '../components/ConfusionMatrix'
import { Glass } from '../components/Glass'
import { Metric } from '../components/Metric'
import { ARCH_LABEL, LANG_LABEL } from '../lib/labels'
import { emotionColor, emotionLabel } from '../lib/emotions'
import { chance, fetchIndex, fetchRun, pct, type RunStats, type StatsIndex } from '../lib/stats'

const tooltip = { contentStyle: { background: '#0b1020', border: '1px solid rgba(255,255,255,.15)', borderRadius: 12 } }

export default function Stats() {
  const [index, setIndex] = useState<StatsIndex>()
  const [id, setId] = useState<string>()
  const [run, setRun] = useState<RunStats>()
  const [error, setError] = useState('')

  useEffect(() => { fetchIndex().then((i) => { setIndex(i); setId(i.runs[0]?.id) }).catch((e) => setError(e.message)) }, [])
  useEffect(() => { if (id) fetchRun(id).then(setRun).catch((e) => setError(e.message)) }, [id])

  if (error) return <Glass><p role="alert">{error}</p></Glass>
  if (!index || !run) return <Glass><p>Loading model statistics…</p></Glass>

  const history = run.history.epoch.map((e, i) => ({ epoch: e, train: run.history.train_loss[i], val: run.history.val_loss[i], uar: run.history.val_uar[i] }))
  return (
    <div className="grid gap-5">
      <Glass>
        <h1 className="m-0 text-2xl font-bold">Model statistics</h1>
        <label className="mt-3 block text-sm">Model{' '}
          <select value={id} onChange={(e) => setId(e.target.value)} className="rounded-lg border border-white/15 bg-black/30 px-3 py-1.5">
            {index.runs.map((r) => <option key={r.id} value={r.id}>{ARCH_LABEL[r.arch] ?? r.arch} — {LANG_LABEL[r.language]}</option>)}
          </select></label>
        <p className="mb-0 mt-3 text-xs text-[var(--muted)]">
          {run.protocol === 'cv5' ? 'Evaluated with 5-fold leave-speakers-out cross-validation (few speakers).' : 'Evaluated on held-out test speakers.'}
          {' '}{run.classes.length} classes · {run.n_train} training clips · {run.n_test} test predictions.
        </p>
        {!run.speaker_independent && <p className="mb-0 mt-2 rounded-xl border border-amber-300/30 bg-amber-300/10 p-3 text-xs text-amber-100">
          This corpus does not identify its speakers, so speaker independence is not guaranteed and these scores may be optimistic.</p>}
      </Glass>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <Metric label="Unweighted recall (UAR)" value={pct(run.metrics.uar)} hint={`chance ${pct(chance(run.classes.length))}`} />
        <Metric label="Accuracy" value={pct(run.metrics.accuracy)} />
        <Metric label="Macro F1" value={pct(run.metrics.macro_f1)} />
        <Metric label="Parameters" value={run.params >= 1e6 ? `${(run.params / 1e6).toFixed(2)} M` : `${(run.params / 1e3).toFixed(0)} k`} hint={`${run.size_mb} MB`} />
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
    </div>
  )
}
