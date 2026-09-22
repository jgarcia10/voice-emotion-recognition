import type { KeyboardEvent } from 'react'

export function Switch({ checked, onChange, ariaLabel }: {
  checked: boolean
  onChange: (checked: boolean) => void
  ariaLabel?: string
}) {
  const toggle = () => onChange(!checked)
  const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); toggle() }
  }

  return (
    <button type="button" role="switch" aria-checked={checked} aria-label={ariaLabel}
      onClick={toggle} onKeyDown={onKeyDown} className="switch" />
  )
}
