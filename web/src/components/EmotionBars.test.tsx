import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'
import type { Prediction } from '../lib/api'
import { EmotionBars } from './EmotionBars'

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.restoreAllMocks() })

const prediction: Prediction = {
  model_id: 'm1',
  arch: 'scratch_cnn',
  language: 'en',
  classes: ['happiness', 'sadness'],
  probs: [0.8, 0.2],
  top: 'happiness',
  latency_ms: 42,
}

test('renders bars already at their final width when prefers-reduced-motion is set', () => {
  vi.stubGlobal('matchMedia', (query: string) => ({
    matches: true,
    media: query,
    addEventListener: () => {},
    removeEventListener: () => {},
  }))
  render(<EmotionBars prediction={prediction} />)
  const bars = screen.getAllByTestId('bar-fill')
  expect(bars[0].style.width).toBe('80%')
  expect(bars[1].style.width).toBe('20%')
})

test('renders without error when reduced motion is not set', () => {
  expect(() => render(<EmotionBars prediction={prediction} />)).not.toThrow()
})
