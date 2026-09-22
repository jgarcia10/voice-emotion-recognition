import { motion, useReducedMotion } from 'framer-motion'
import { useId, useRef } from 'react'
import type { KeyboardEvent } from 'react'
import { tint } from '../lib/colors'

export type ArchTabOption = { value: string; label: string; count: number; color?: string }

export function ArchTabs({ options, value, onChange, ariaLabel }: {
  options: ArchTabOption[]
  value: string
  onChange: (value: string) => void
  ariaLabel: string
}) {
  const reduceMotion = useReducedMotion()
  const uid = useId()
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([])

  const move = (delta: number) => {
    const i = options.findIndex((o) => o.value === value)
    if (i === -1 || options.length === 0) return
    const nextIndex = (i + delta + options.length) % options.length
    onChange(options[nextIndex].value)
    tabRefs.current[nextIndex]?.focus()
  }

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { e.preventDefault(); move(1) }
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { e.preventDefault(); move(-1) }
  }

  return (
    <div role="tablist" aria-label={ariaLabel} className="arch-tabs" onKeyDown={onKeyDown}>
      {options.map((option, i) => {
        const selected = option.value === value
        return (
          <button key={option.value} ref={(el) => { tabRefs.current[i] = el }}
            type="button" role="tab" aria-selected={selected} tabIndex={selected ? 0 : -1}
            onClick={() => onChange(option.value)} className="arch-tab relative">
            {selected && (
              <motion.div layoutId={reduceMotion ? undefined : `arch-tab-thumb-${uid}`} data-testid="arch-tab-thumb"
                className="arch-tab-thumb"
                style={option.color ? { background: tint(option.color, 0.18), borderColor: tint(option.color, 0.35) } : undefined}
                transition={reduceMotion ? { duration: 0 } : { type: 'spring', stiffness: 500, damping: 35 }} />
            )}
            <span className="relative">{option.label}</span>
            <span className="arch-tab-count relative">{option.count}</span>
          </button>
        )
      })}
    </div>
  )
}
