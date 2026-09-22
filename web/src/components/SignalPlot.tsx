import { motion, useReducedMotion } from 'framer-motion'

type Series = { values: (number | null)[]; color: string; label: string }

export function SignalPlot({ series, height = 120, min, max }: { series: Series[]; height?: number; min?: number; max?: number }) {
  const reduceMotion = useReducedMotion()
  const W = 600
  const all = series.flatMap((s) => s.values).filter((v): v is number => v != null)
  const lo = min ?? Math.min(...all), hi = max ?? Math.max(...all)
  const path = (values: (number | null)[]) => {
    let d = '', pen = false
    values.forEach((v, i) => {
      if (v == null) { pen = false; return }
      const x = (i / Math.max(1, values.length - 1)) * W
      const y = height - 6 - ((v - lo) / (hi - lo || 1)) * (height - 12)
      d += `${pen ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`
      pen = true
    })
    return d
  }
  return (
    <figure className="m-0">
      <svg viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" className="block w-full" style={{ height }} role="img"
        aria-label={series.map((s) => s.label).join(' and ')}>
        {series.map((s) => (
          <motion.path key={s.label} d={path(s.values)} fill="none" stroke={s.color} strokeWidth={1.8} vectorEffect="non-scaling-stroke"
            initial={reduceMotion ? false : { pathLength: 0 }} animate={{ pathLength: 1 }}
            transition={reduceMotion ? { duration: 0 } : { duration: 1.1, ease: 'easeOut' }} />
        ))}
      </svg>
      <figcaption className="mt-1 flex flex-wrap gap-3 text-xs text-[var(--muted)]">
        {series.map((s) => <span key={s.label} className="flex items-center gap-1.5">
          <span className="h-0.5 w-4 rounded" style={{ background: s.color }} />{s.label}</span>)}
      </figcaption>
    </figure>
  )
}
