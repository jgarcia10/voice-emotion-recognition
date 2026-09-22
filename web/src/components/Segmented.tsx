import { motion, useReducedMotion } from 'framer-motion'
import type { KeyboardEvent } from 'react'

export type SegmentedOption = { value: string; label: string; color?: string }

function tint(color: string, alpha: number) {
  const hex = color.replace('#', '')
  const r = parseInt(hex.slice(0, 2), 16)
  const g = parseInt(hex.slice(2, 4), 16)
  const b = parseInt(hex.slice(4, 6), 16)
  return `rgba(${r}, ${g}, ${b}, ${alpha})`
}

export function Segmented({ options, value, onChange, ariaLabel }: {
  options: SegmentedOption[]
  value: string
  onChange: (value: string) => void
  ariaLabel: string
}) {
  const reduceMotion = useReducedMotion()

  const move = (delta: number) => {
    const i = options.findIndex((o) => o.value === value)
    if (i === -1 || options.length === 0) return
    const next = options[(i + delta + options.length) % options.length]
    onChange(next.value)
  }

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { e.preventDefault(); move(1) }
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { e.preventDefault(); move(-1) }
  }

  return (
    <div role="radiogroup" aria-label={ariaLabel} className="segmented" onKeyDown={onKeyDown}>
      {options.map((option) => {
        const selected = option.value === value
        return (
          <button key={option.value} type="button" role="radio" aria-checked={selected} tabIndex={selected ? 0 : -1}
            onClick={() => onChange(option.value)}
            className="relative rounded-full px-3 py-1.5 text-sm font-medium transition-colors"
            style={{ color: selected ? 'var(--text)' : 'var(--muted)' }}>
            {selected && (
              <motion.div layoutId={reduceMotion ? undefined : 'segmented-thumb'} className="segmented-thumb"
                style={{ left: 0, right: 0, background: option.color ? tint(option.color, 0.25) : undefined }}
                transition={reduceMotion ? { duration: 0 } : { type: 'spring', stiffness: 500, damping: 35 }} />
            )}
            <span className="relative">{option.label}</span>
          </button>
        )
      })}
    </div>
  )
}
