import { useEffect, useMemo, useState } from 'react'
import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { Glass } from '../components/Glass'
import { ARCH_LABEL, LANG_LABEL } from '../lib/api'
import { chance, fetchIndex, pct, type StatsIndex } from '../lib/stats'

const ARCH_COLOR: Record<string, string> = { scratch_cnn: '#7c8cff', resnet_ft: '#22d3ee', dilated_cnn: '#f472b6', fusion_cnn: '#a855f7', mlp: '#fbbf24', mlp_ovr: '#84cc16' }
const shade = (v: number) => ({ background: `rgba(124,140,255,${0.06 + v * 0.85})`, color: v > 0.55 ? '#0b1020' : 'var(--text)' })

export default function Compare() {
  const [index, setIndex] = useState<StatsIndex>()
  const [language, setLanguage] = useState('en')
  const [arch, setArch] = useState('')
  useEffect(() => { fetchIndex().then(setIndex) }, [])

  const { archs, langs, crossArchs } = useMemo(() => ({
    archs: [...new Set(index?.runs.map((r) => r.arch))], langs: Object.keys(LANG_LABEL).filter((l) => index?.runs.some((r) => r.language === l)),
    crossArchs: Object.keys(index?.cross_lingual ?? {}).filter((a) => (index?.cross_lingual[a].languages.length ?? 0) > 0),
  }), [index])
  useEffect(() => { if (crossArchs.length) setArch((a) => (a && crossArchs.includes(a) ? a : crossArchs[0])) }, [crossArchs])
  if (!index) return <Glass><p>Loading comparison…</p></Glass>

  const cell = (a: string, l: string) => index.runs.find((r) => r.arch === a && r.language === l)
  const classCount = (l: string) => index.runs.find((r) => r.language === l)?.n_classes
  const weak = langs.filter((l) => index.runs.some((r) => r.language === l && !r.speaker_independent))
  const cross = index.cross_lingual[arch]

  return (
    <div className="grid gap-5">
      <Glass>
        <h1 className="m-0 text-2xl font-bold">Model comparison</h1>
        <p className="mb-4 mt-2 max-w-3xl text-sm text-[var(--muted)]">
          Unweighted average recall (UAR) on unseen speakers. Languages have different numbers of emotion classes, so compare down a column, not across a row.
        </p>
        <div className="overflow-x-auto">
          <table aria-label="UAR by architecture and language" className="w-full border-separate border-spacing-1 text-sm">
            <thead><tr><th />{langs.map((l) => { const n = classCount(l); return (
              <th key={l} scope="col" className="font-medium">
                {LANG_LABEL[l]}
                {n != null && <div className="mt-0.5 font-normal text-[var(--muted)]">{n} classes · chance {pct(chance(n))}</div>}
              </th>) })}</tr></thead>
            <tbody>{archs.map((a) => (
              <tr key={a}><th scope="row" className="whitespace-nowrap pr-3 text-right font-medium">{ARCH_LABEL[a] ?? a}</th>
                {langs.map((l) => { const r = cell(a, l); return (
                  <td key={l} className="rounded-lg py-2.5 text-center tabular-nums" style={r ? shade(r.uar) : undefined}>{r ? pct(r.uar) : '–'}</td>) })}</tr>))}
            </tbody>
          </table>
        </div>
        {weak.map((l) => <p key={l} className="mb-0 mt-3 text-xs text-amber-100">
          {LANG_LABEL[l]} scores are not guaranteed speaker-independent: the corpus does not identify its speakers.</p>)}
      </Glass>

      <Glass>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="m-0 text-sm font-semibold">Accuracy against speed — {LANG_LABEL[language]}</h2>
          <select aria-label="Language" value={language} onChange={(e) => setLanguage(e.target.value)} className="rounded-lg border border-white/15 bg-black/30 px-3 py-1.5 text-sm">
            {langs.map((l) => <option key={l} value={l}>{LANG_LABEL[l]}</option>)}</select>
        </div>
        <ResponsiveContainer width="100%" height={300}>
          <ScatterChart margin={{ top: 16, right: 16, bottom: 28, left: 8 }}>
            <CartesianGrid stroke="rgba(255,255,255,.08)" />
            <XAxis type="number" dataKey="latency_ms" name="CPU latency" unit=" ms" scale="log" domain={['auto', 'auto']} stroke="#9aa4bf" fontSize={11}
              label={{ value: 'CPU latency per clip (log scale)', position: 'insideBottom', offset: -14, fill: '#9aa4bf', fontSize: 11 }} />
            <YAxis type="number" dataKey="uar" name="UAR" domain={[0, 1]} tickFormatter={(v) => `${v * 100}%`} stroke="#9aa4bf" fontSize={11} />
            <ZAxis type="number" dataKey="params" range={[80, 900]} name="parameters" />
            <Tooltip cursor={{ strokeDasharray: '3 3' }} contentStyle={{ background: '#0b1020', border: '1px solid rgba(255,255,255,.15)', borderRadius: 12 }}
              formatter={(v, n) => (n === 'UAR' ? pct(v as number) : n === 'parameters' ? (v as number).toLocaleString() : v)} />
            {archs.map((a) => <Scatter key={a} name={ARCH_LABEL[a] ?? a} fill={ARCH_COLOR[a] ?? '#94a3b8'}
              data={index.runs.filter((r) => r.arch === a && r.language === language)} />)}
          </ScatterChart>
        </ResponsiveContainer>
        <ul className="m-0 flex list-none flex-wrap gap-3 p-0 text-xs text-[var(--muted)]">
          {archs.map((a) => <li key={a} className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full" style={{ background: ARCH_COLOR[a] }} />{ARCH_LABEL[a] ?? a}</li>)}
          <li>· bubble area = parameter count</li></ul>
      </Glass>

      {cross && <Glass>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="m-0 text-sm font-semibold">Cross-lingual transfer — train on the row, test on the column</h2>
          <select aria-label="Architecture" value={arch} onChange={(e) => setArch(e.target.value)} className="rounded-lg border border-white/15 bg-black/30 px-3 py-1.5 text-sm">
            {crossArchs.map((a) => <option key={a} value={a}>{ARCH_LABEL[a] ?? a}</option>)}</select>
        </div>
        <div className="mt-3 overflow-x-auto">
          <table aria-label="Cross-lingual transfer UAR" className="w-full border-separate border-spacing-1 text-sm">
            <thead><tr><th />{cross.languages.map((l) => <th key={l} scope="col" className="font-medium">{LANG_LABEL[l]}</th>)}</tr></thead>
            <tbody>{cross.uar.map((row, i) => (
              <tr key={cross.languages[i]}><th scope="row" className="pr-3 text-right font-medium">{LANG_LABEL[cross.languages[i]]}</th>
                {row.map((v, j) => <td key={j} className="rounded-lg py-2.5 text-center tabular-nums" style={v == null ? undefined : shade(v)}>{v == null ? '–' : pct(v)}</td>)}</tr>))}
            </tbody>
          </table>
        </div>
        <p className="mb-0 mt-3 text-xs text-[var(--muted)]">Scored only on the emotions both languages share. The diagonal uses the deployed model on its own held-out speakers, so it can differ slightly from the cross-validated headline figure.</p>
      </Glass>}
    </div>
  )
}
