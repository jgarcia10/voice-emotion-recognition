import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'
import { Counter } from './Counter'
import { pct } from '../lib/stats'

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

test('renders the final formatted value immediately when matchMedia is unavailable (the default test environment)', () => {
  render(<Counter value={0.68} format={pct} />)
  expect(screen.getByText('68.0%')).toBeInTheDocument()
})

test('updates to a new value immediately (no matchMedia) when the value prop changes', () => {
  const { rerender } = render(<Counter value={0.4} format={pct} />)
  expect(screen.getByText('40.0%')).toBeInTheDocument()
  rerender(<Counter value={0.9} format={pct} />)
  expect(screen.getByText('90.0%')).toBeInTheDocument()
})

test('renders without throwing when prefers-reduced-motion is stubbed, and settles on the final value', async () => {
  vi.stubGlobal('matchMedia', (query: string) => ({
    matches: true,
    media: query,
    addEventListener: () => {},
    removeEventListener: () => {},
  }))
  expect(() => render(<Counter value={0.68} format={pct} />)).not.toThrow()
  await waitFor(() => expect(screen.getByText('68.0%')).toBeInTheDocument())
})
