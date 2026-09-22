import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { motion, useReducedMotion } from 'framer-motion'
import { Glass } from '../components/Glass'
import { Segmented } from '../components/Segmented'
import { ARCH_COLOR, LANG_COLOR } from '../lib/colors'
import { ARCH_LABEL, LANG_LABEL } from '../lib/labels'
import { emotionColor, emotionLabel } from '../lib/emotions'
import { chance, fetchIndex, fetchRun, formatParams, pct, type RunStats, type StatsIndex } from '../lib/stats'

const shade = (v: number) => ({ background: `rgba(124,140,255,${0.06 + v * 0.85})`, color: v > 0.55 ? '#0b1020' : 'var(--text)' })
const ROW_COLS = 'grid-cols-[1.25rem_5.5rem_1fr_3.5rem] sm:grid-cols-[1.25rem_9rem_1fr_4rem]'

export default function Compare() {
  const [index, setIndex] = useState<StatsIndex>()
  const [language, setLanguage] = useState('')
  const [heatRuns, setHeatRuns] = useState<RunStats[]>()
  const [arch, setArch] = useState('')
  const [error, setError] = useState('')
  const reduceMotion = useReducedMotion()

  useEffect(() => { fetchIndex().then(setIndex).catch((e: Error) => setError(e.message)) }, [])

  const langs = useMemo(() => {
    if (!index) return [] as string[]
    const present = new Set(index.runs.map((r) => r.language))
    return Object.keys(LANG_LABEL).filter((l) => present.has(l))
  }, [index])

  useEffect(() => {
    if (!language && langs.length) setLanguage(langs.includes('en') ? 'en' : langs[0])
  }, [langs, language])

  const leaderboard = useMemo(
    () => (index?.runs.filter((r) => r.language === language) ?? []).slice().sort((a, b) => b.uar - a.uar),
    [index, language],
  )
  const runIds = leaderboard.map((r) => r.id).join(',')

  useEffect(() => {
    if (!runIds) { setHeatRuns(undefined); return }
    let cancelled = false
    setHeatRuns(undefined)
    Promise.all(leaderboard.map((r) => fetchRun(r.id)))
      .then((results) => { if (!cancelled) setHeatRuns(results) })
      .catch((e: Error) => { if (!cancelled) setError(e.message) })
    return () => { cancelled = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runIds])

  const crossArchs = useMemo(() => {
    const cl = index?.cross_lingual ?? {}
    return Object.keys(cl).filter((a) => cl[a].languages.length > 1)
  }, [index])
  useEffect(() => {
    if (crossArchs.length) setArch((a) => (a && crossArchs.includes(a) ? a : crossArchs[0]))
  }, [crossArchs])

  if (error) return <Glass><p role="alert">{error}</p></Glass>
  if (!index || !language) return <Glass><p>Loading comparison…</p></Glass>

  const nClasses = leaderboard[0]?.n_classes
  const chanceValue = nClasses ? chance(nClasses) : 0
  const mixedClasses = new Set(leaderboard.map((r) => r.n_classes)).size > 1
  const weak = leaderboard.some((r) => !r.speaker_independent)
  const emotions: string[] = []
  heatRuns?.forEach((r) => r.classes.forEach((c) => { if (!emotions.includes(c)) emotions.push(c) }))
  const recallFor = (run: RunStats, label: string) => run.per_class.find((c) => c.label === label)?.recall
  const cross = index.cross_lingual[arch]

  return (
    <div className="grid gap-5">
      <Glass>
        <h1 className="m-0 text-2xl font-bold">Compare the models</h1>
        <p className="mb-4 mt-2 max-w-2xl text-sm text-[var(--muted)]">
          Pick a language; models are ranked by unweighted average recall on speakers they never heard.
        </p>
        <Segmented ariaLabel="Language" value={language} onChange={setLanguage}
          options={langs.map((l) => ({ value: l, label: LANG_LABEL[l], color: LANG_COLOR[l] }))} />
        {!mixedClasses && nClasses != null && (
          <p className="mb-0 mt-3 text-xs text-[var(--muted)]">{nClasses} emotion classes · chance level {pct(chanceValue)}</p>
        )}
        {mixedClasses && (
          <p className="mb-0 mt-3 text-xs text-[var(--muted)]">Models in this language were trained on different class sets.</p>
        )}
        {weak && (
          <p className="mb-0 mt-2 rounded-xl border border-amber-300/30 bg-amber-300/10 p-3 text-xs text-amber-100">
            Speaker independence is not guaranteed for this corpus (no speaker IDs)
          </p>
        )}
      </Glass>

      <Glass>
        <h2 className="m-0 mb-3 text-sm font-semibold">Leaderboard — {LANG_LABEL[language]}</h2>
        {!mixedClasses && (
          <div aria-hidden className={`grid ${ROW_COLS} gap-x-3 px-1`}>
            <span /><span />
            <div className="relative h-4">
              <span className="absolute -translate-x-1/2 text-[10px] uppercase tracking-wide text-[var(--muted)]"
                style={{ left: `${chanceValue * 100}%` }}>chance</span>
            </div>
            <span />
          </div>
        )}
        <ol aria-label={`Leaderboard — ${LANG_LABEL[language]}`} className="m-0 mt-1 flex list-none flex-col gap-3 p-0">
          {leaderboard.map((r, i) => (
            <motion.li key={r.id} layout={reduceMotion ? undefined : 'position'}>
              <Link to={`/stats?arch=${r.arch}&language=${r.language}`}
                className={`grid ${ROW_COLS} items-center gap-x-3 gap-y-1 rounded-xl px-1 py-1 no-underline transition-colors hover:bg-white/5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]`}>
                <span className="text-right text-sm text-[var(--muted)]">{i + 1}</span>
                <span className="truncate text-sm font-medium text-[var(--text)]">{ARCH_LABEL[r.arch] ?? r.arch}</span>
                <div className="relative h-7 min-w-0 overflow-hidden rounded-full bg-white/5">
                  <div aria-hidden className="pointer-events-none absolute inset-y-0 z-10 border-l border-dashed border-white/30"
                    style={{ left: `${chance(r.n_classes) * 100}%` }} />
                  <motion.div layout={reduceMotion ? undefined : true}
                    initial={reduceMotion ? false : { width: 0 }}
                    animate={{ width: `${r.uar * 100}%` }}
                    transition={reduceMotion ? { duration: 0 } : { type: 'spring', stiffness: 220, damping: 28 }}
                    className="relative h-full rounded-full" style={{ background: ARCH_COLOR[r.arch] ?? '#94a3b8' }} />
                </div>
                <div className="text-right">
                  <div className="text-sm font-semibold tabular-nums">{pct(r.uar)}</div>
                  {mixedClasses && (
                    <div className="text-[10px] text-[var(--muted)]">{r.n_classes} classes · chance {pct(chance(r.n_classes))}</div>
                  )}
                </div>
                <p className="col-span-3 col-start-2 mb-0 text-xs text-[var(--muted)]">
                  acc {pct(r.accuracy)} · F1 {pct(r.macro_f1)} · {formatParams(r.params)} params · {r.latency_ms} ms
                </p>
              </Link>
            </motion.li>
          ))}
        </ol>
      </Glass>

      <Glass>
        <h2 className="m-0 text-sm font-semibold">Recall per emotion — {LANG_LABEL[language]}</h2>
        {!heatRuns ? (
          <div className="mt-4 space-y-2" aria-hidden>
            {leaderboard.map((r) => (
              <div key={r.id} className={`h-8 rounded-lg bg-white/5 ${reduceMotion ? '' : 'animate-pulse'}`} />
            ))}
          </div>
        ) : (
          <div className="mt-4 overflow-x-auto">
            <table aria-label="Recall per emotion and architecture" className="w-full border-separate border-spacing-1 text-sm">
              <thead>
                <tr>
                  <th />
                  {emotions.map((e) => (
                    <th key={e} scope="col" className="font-medium" style={{ color: emotionColor(e) }}>{emotionLabel(e)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {heatRuns.map((run) => (
                  <tr key={run.id}>
                    <th scope="row" className="whitespace-nowrap pr-3 text-right font-medium">{ARCH_LABEL[run.arch] ?? run.arch}</th>
                    {emotions.map((e) => {
                      const recall = recallFor(run, e)
                      return (
                        <td key={e} className="rounded-lg py-2.5 text-center tabular-nums" style={recall == null ? undefined : shade(recall)}>
                          {recall == null ? '–' : pct(recall)}
                        </td>
                      )
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="mb-0 mt-3 text-xs text-[var(--muted)]">Which emotions each model recognises — recall per class, higher is better.</p>
      </Glass>

      {cross && (
        <Glass as="details">
          <summary className="cursor-pointer text-sm font-semibold">Transfer between languages — train on one, test on another</summary>
          <div className="mt-4">
            <p className="max-w-2xl text-sm text-[var(--muted)]">
              Each row is a model trained on one language, each column the language it was tested on, scored only on the emotions both share.
              Read down a column to see which training language transfers best to it.
            </p>
            {crossArchs.length > 1 && (
              <label className="mt-3 block text-sm">Architecture{' '}
                <select aria-label="Architecture" value={arch} onChange={(e) => setArch(e.target.value)}
                  className="rounded-lg border border-white/15 bg-black/30 px-3 py-1.5 text-sm">
                  {crossArchs.map((a) => <option key={a} value={a}>{ARCH_LABEL[a] ?? a}</option>)}
                </select></label>
            )}
            <div className="mt-3 overflow-x-auto">
              <table aria-label="Cross-lingual transfer UAR" className="w-full border-separate border-spacing-1 text-sm">
                <thead><tr><th />{cross.languages.map((l) => <th key={l} scope="col" className="font-medium">{LANG_LABEL[l]}</th>)}</tr></thead>
                <tbody>{cross.uar.map((row, i) => (
                  <tr key={cross.languages[i]}>
                    <th scope="row" className="pr-3 text-right font-medium">{LANG_LABEL[cross.languages[i]]}</th>
                    {row.map((v, j) => (
                      <td key={j} className="rounded-lg py-2.5 text-center tabular-nums" style={v == null ? undefined : shade(v)}>{v == null ? '–' : pct(v)}</td>
                    ))}
                  </tr>
                ))}</tbody>
              </table>
            </div>
            <p className="mb-0 mt-3 text-xs text-[var(--muted)]">
              Scored only on the emotions both languages share. The diagonal uses the deployed model on its own held-out speakers, so it can differ slightly from the cross-validated headline figure.
            </p>
          </div>
        </Glass>
      )}
    </div>
  )
}
