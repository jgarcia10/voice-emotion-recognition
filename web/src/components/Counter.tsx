import { animate, useMotionValue, useReducedMotion } from 'framer-motion'
import { useEffect, useState } from 'react'

const DURATION = 0.7

/** Animates a number from 0 to `value`, formatting every intermediate frame with `format`.
 * Skips the animation (renders the final value immediately) when the viewer prefers reduced
 * motion, or when `matchMedia` isn't available (e.g. in tests) — there's nothing to animate against. */
export function Counter({ value, format, className }: {
  value: number
  format: (n: number) => string
  className?: string
}) {
  const reduceMotion = useReducedMotion()
  const canAnimate = !reduceMotion && typeof window !== 'undefined' && typeof window.matchMedia === 'function'
  const motionValue = useMotionValue(canAnimate ? 0 : value)
  const [text, setText] = useState(() => format(canAnimate ? 0 : value))

  useEffect(() => {
    if (!canAnimate) { motionValue.set(value); setText(format(value)); return }
    const controls = animate(motionValue, value, { duration: DURATION, onUpdate: (v) => setText(format(v)) })
    return () => controls.stop()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [value, canAnimate])

  return <span className={className}>{text}</span>
}
