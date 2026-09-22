import type { KeyboardEvent } from 'react'

export function Switch({ checked, onChange, ariaLabel, tabIndex, decorative, 'aria-hidden': ariaHidden }: {
  checked: boolean
  onChange: (checked: boolean) => void
  ariaLabel?: string
  tabIndex?: number
  /** A purely visual indicator that mirrors another control's state; not itself interactive. */
  decorative?: boolean
  'aria-hidden'?: boolean
}) {
  const toggle = () => onChange(!checked)
  const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); toggle() }
  }

  return (
    <button type="button" role="switch" aria-checked={checked} aria-label={ariaLabel}
      aria-hidden={ariaHidden} tabIndex={tabIndex}
      onClick={decorative ? undefined : toggle} onKeyDown={decorative ? undefined : onKeyDown}
      className="switch" />
  )
}
