import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'
import { Switch } from './Switch'

afterEach(() => { cleanup(); vi.restoreAllMocks() })

test('renders with the given checked state and label', () => {
  render(<Switch checked={false} onChange={() => {}} ariaLabel="Dark mode" />)
  expect(screen.getByRole('switch', { name: 'Dark mode' })).toHaveAttribute('aria-checked', 'false')
})

test('clicking calls onChange with the toggled value', () => {
  const onChange = vi.fn()
  render(<Switch checked={false} onChange={onChange} ariaLabel="Dark mode" />)
  fireEvent.click(screen.getByRole('switch'))
  expect(onChange).toHaveBeenCalledWith(true)
})

test('pressing Space toggles the switch', () => {
  const onChange = vi.fn()
  render(<Switch checked ariaLabel="Dark mode" onChange={onChange} />)
  fireEvent.keyDown(screen.getByRole('switch'), { key: ' ' })
  expect(onChange).toHaveBeenCalledWith(false)
})

test('pressing Enter toggles the switch', () => {
  const onChange = vi.fn()
  render(<Switch checked={false} onChange={onChange} ariaLabel="Dark mode" />)
  fireEvent.keyDown(screen.getByRole('switch'), { key: 'Enter' })
  expect(onChange).toHaveBeenCalledWith(true)
})
