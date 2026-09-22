import { fireEvent, render, screen } from '@testing-library/react'
import { expect, test, vi } from 'vitest'
import type { ModelInfo } from '../lib/api'
import { ModelCard } from './ModelCard'

const MODEL: ModelInfo = {
  id: 'scratch_cnn_de',
  arch: 'scratch_cnn',
  language: 'de',
  classes: ['anger', 'happiness', 'sadness'],
  input_kind: 'mel',
  uar: 0.62,
  accuracy: 0.6,
  speaker_independent: true,
}

test('renders the arch label, UAR percentage and class count', () => {
  render(<ModelCard model={MODEL} selected={false} onToggle={() => {}} />)
  expect(screen.getByText('CNN from scratch')).toBeInTheDocument()
  expect(screen.getByText('62%')).toBeInTheDocument()
  expect(screen.getByText('3 classes')).toBeInTheDocument()
})

test('shows the amber not-speaker-independent pill when the model is not speaker-independent', () => {
  render(<ModelCard model={{ ...MODEL, speaker_independent: false }} selected={false} onToggle={() => {}} />)
  expect(screen.getByText(/not speaker-independent/i)).toBeInTheDocument()
})

test('does not show the pill when the model is speaker-independent', () => {
  render(<ModelCard model={MODEL} selected={false} onToggle={() => {}} />)
  expect(screen.queryByText(/not speaker-independent/i)).not.toBeInTheDocument()
})

test('reflects the selected state via aria-pressed on the card and the corner switch', () => {
  render(<ModelCard model={MODEL} selected onToggle={() => {}} />)
  expect(screen.getByRole('button', { pressed: true })).toBeInTheDocument()
  expect(screen.getByRole('switch', { hidden: true })).toHaveAttribute('aria-checked', 'true')
})

test('clicking the card calls onToggle exactly once', () => {
  const onToggle = vi.fn()
  render(<ModelCard model={MODEL} selected={false} onToggle={onToggle} />)
  fireEvent.click(screen.getByRole('button', { name: /CNN from scratch/i }))
  expect(onToggle).toHaveBeenCalledTimes(1)
})

test('clicking the corner switch also calls onToggle exactly once (does not double-fire via bubbling)', () => {
  const onToggle = vi.fn()
  render(<ModelCard model={MODEL} selected={false} onToggle={onToggle} />)
  fireEvent.click(screen.getByRole('switch', { hidden: true }))
  expect(onToggle).toHaveBeenCalledTimes(1)
})

test('focusing the card and pressing Enter, then Space, calls onToggle exactly once each', () => {
  const onToggle = vi.fn()
  render(<ModelCard model={MODEL} selected={false} onToggle={onToggle} />)
  const card = screen.getByRole('button', { name: /CNN from scratch/i })
  card.focus()

  fireEvent.keyDown(card, { key: 'Enter' })
  expect(onToggle).toHaveBeenCalledTimes(1)

  fireEvent.keyDown(card, { key: ' ' })
  expect(onToggle).toHaveBeenCalledTimes(2)
})

test('pressing a key on the corner switch does not double-fire onToggle via bubbling to the card', () => {
  const onToggle = vi.fn()
  render(<ModelCard model={MODEL} selected={false} onToggle={onToggle} />)
  fireEvent.keyDown(screen.getByRole('switch', { hidden: true }), { key: 'Enter' })
  expect(onToggle).toHaveBeenCalledTimes(1)
})

test('the corner switch is aria-hidden and not focusable; the card carries keyboard focus', () => {
  render(<ModelCard model={MODEL} selected={false} onToggle={() => {}} />)
  const corner = screen.getByRole('switch', { hidden: true })
  expect(corner).toHaveAttribute('aria-hidden', 'true')
  expect(corner).toHaveAttribute('tabindex', '-1')
  expect(screen.getByRole('button', { name: /CNN from scratch/i })).toHaveAttribute('tabindex', '0')
})
