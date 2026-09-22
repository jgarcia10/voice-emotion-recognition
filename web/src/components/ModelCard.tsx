import { motion, useReducedMotion } from 'framer-motion'
import { useEffect, useRef, type KeyboardEvent } from 'react'
import { ARCH_LABEL, type ModelInfo } from '../lib/api'
import { Switch } from './Switch'

const SPEAKER_TITLE =
  'This corpus (e.g. MESD) does not identify its speakers, so the split is not guaranteed speaker-independent — the same voice may appear in both training and test.'

type Family = 'cnn' | 'fc' | 'fusion' | 'ovr'

function familyOf(arch: string): Family {
  if (arch === 'fusion_cnn') return 'fusion'
  if (arch === 'mlp_ovr') return 'ovr'
  if (arch === 'mlp') return 'fc'
  return 'cnn'
}

function Grid({ size = 4, cells = [1, 6, 11] }: { size?: number; cells?: number[] }) {
  return (
    <>
      {cells.flatMap((x) => cells.map((y) => (
        <rect key={`${x}-${y}`} x={x} y={y} width={size} height={size} rx={size / 4} fill="currentColor" />
      )))}
    </>
  )
}

function Bars() {
  return (
    <>
      <rect x="1" y="2" width="10" height="2.6" rx="1" fill="currentColor" opacity="0.9" />
      <rect x="1" y="6.8" width="14" height="2.6" rx="1" fill="currentColor" opacity="0.7" />
      <rect x="1" y="11.6" width="7" height="2.6" rx="1" fill="currentColor" opacity="0.5" />
    </>
  )
}

function Dots() {
  return (
    <>
      {[2, 8, 14].flatMap((cx) => [4, 12].map((cy) => (
        <circle key={`${cx}-${cy}`} cx={cx} cy={cy} r="1.7" fill="currentColor" />
      )))}
    </>
  )
}

function FamilyGlyph({ family }: { family: Family }) {
  return (
    <svg viewBox="0 0 16 16" width="18" height="18" aria-hidden="true" className="shrink-0">
      {family === 'cnn' && <Grid />}
      {family === 'fc' && <Bars />}
      {family === 'ovr' && <Dots />}
      {family === 'fusion' && (
        <g>
          <g transform="translate(0,0) scale(0.62)"><Grid /></g>
          <g transform="translate(9,9) scale(0.62)"><Bars /></g>
        </g>
      )}
    </svg>
  )
}

export function ModelCard({ model, selected, onToggle }: {
  model: ModelInfo
  selected: boolean
  onToggle: () => void
}) {
  const reduceMotion = useReducedMotion()
  const family = familyOf(model.arch)
  const archLabel = ARCH_LABEL[model.arch] ?? model.arch
  const uarPct = Math.round(model.uar * 100)
  const switchWrapRef = useRef<HTMLDivElement>(null)

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); onToggle() }
  }

  // The card itself is the keyboard-operable control; the corner Switch only mirrors its
  // state, so it must not be a separate tab stop. Switch.tsx doesn't accept a tabIndex prop
  // (out of scope for this fix), so set it on the rendered button directly.
  useEffect(() => {
    switchWrapRef.current?.querySelector('button')?.setAttribute('tabindex', '-1')
  })

  return (
    <motion.div
      role="button"
      tabIndex={0}
      aria-pressed={selected}
      onClick={onToggle}
      onKeyDown={onKeyDown}
      whileHover={reduceMotion ? undefined : { y: -2 }}
      transition={reduceMotion ? { duration: 0 } : undefined}
      className="card-toggle relative grid cursor-pointer gap-3 text-left"
    >
      <div ref={switchWrapRef} className="absolute right-3 top-3"
        onClick={(e) => e.stopPropagation()} onKeyDown={(e) => e.stopPropagation()}>
        <Switch checked={selected} onChange={onToggle} ariaLabel={`Use ${archLabel} for prediction`} />
      </div>

      <div className="flex items-center gap-2 pr-10 text-[var(--text)]">
        <FamilyGlyph family={family} />
        <span className="text-sm font-semibold">{archLabel}</span>
      </div>

      <div className="grid gap-1">
        <div className="flex items-baseline justify-between text-xs text-[var(--muted)]">
          <span>UAR</span>
          <span className="tabular-nums">{uarPct}%</span>
        </div>
        <div className="h-1.5 overflow-hidden rounded-full bg-white/10">
          <div className="h-full rounded-full" style={{ width: `${uarPct}%`, background: 'var(--accent)' }} />
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--muted)]">
        <span>{model.classes.length} classes</span>
        {!model.speaker_independent && (
          <span title={SPEAKER_TITLE}
            className="rounded-full border border-amber-400/40 bg-amber-400/10 px-2 py-0.5 text-amber-300">
            ⚠ not speaker-independent
          </span>
        )}
      </div>
    </motion.div>
  )
}
