import { motion, useReducedMotion } from 'framer-motion'
import { ARCH_LABEL, LANG_LABEL, type Prediction } from '../lib/api'
import { emotionColor, emotionLabel } from '../lib/emotions'
import { Glass } from './Glass'

export function EmotionBars({ prediction: p }: { prediction: Prediction }) {
  const reduceMotion = useReducedMotion()
  const order = p.classes.map((c, i) => ({ c, v: p.probs[i] })).sort((a, b) => b.v - a.v)
  return (
    <Glass>
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="m-0 text-sm font-semibold">{ARCH_LABEL[p.arch] ?? p.arch}</h3>
        <span className="text-xs text-[var(--muted)]">{LANG_LABEL[p.language]} · {p.latency_ms} ms</span>
      </div>
      <motion.p className="display my-3 text-3xl font-bold" style={{ color: emotionColor(p.top) }}
        initial={reduceMotion ? false : { opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}
        transition={reduceMotion ? { duration: 0 } : undefined}>{emotionLabel(p.top)}</motion.p>
      <ul className="m-0 grid list-none gap-2 p-0">
        {order.map(({ c, v }, i) => (
          <li key={c} className="grid grid-cols-[84px_1fr_44px] items-center gap-2 text-xs">
            <span className="text-[var(--muted)]">{emotionLabel(c)}</span>
            <span className="h-2 overflow-hidden rounded-full bg-white/10">
              <motion.span className="block h-full rounded-full" data-testid="bar-fill" style={{ background: emotionColor(c) }}
                initial={reduceMotion ? false : { width: 0 }} animate={{ width: `${v * 100}%` }}
                transition={reduceMotion ? { duration: 0 } : { delay: 0.05 * i, type: 'spring', stiffness: 120, damping: 20 }} />
            </span>
            <span className="text-right tabular-nums">{(v * 100).toFixed(0)}%</span>
          </li>
        ))}
      </ul>
    </Glass>
  )
}
