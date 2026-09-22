import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, expect, test, vi } from 'vitest'
import { INDEX, MLP_RUN, RUN } from '../test/fixtures/stats'
import Stats from './Stats'

vi.mock('../lib/stats', async (orig) => ({
  ...(await orig<typeof import('../lib/stats')>()),
  fetchIndex: vi.fn(async () => INDEX),
  fetchRun: vi.fn(async (id: string) => (id === 'mlp_en' ? MLP_RUN : RUN)),
}))

afterEach(() => {
  cleanup()
  try { localStorage.clear() } catch { /* ignore */ }
})

test('shows metrics, the confusion matrix and the speaker-independence caveat', async () => {
  render(<MemoryRouter><Stats /></MemoryRouter>)
  expect(await screen.findByText('68.0%')).toBeInTheDocument()                 // UAR
  expect(screen.getByText(/chance 33.3%/i)).toBeInTheDocument()
  expect(screen.getByRole('table', { name: /confusion matrix/i })).toBeInTheDocument()
  expect(screen.getByText('90')).toBeInTheDocument()
  expect(screen.getByText(/speaker independence is not guaranteed/i)).toBeInTheDocument()
  expect(screen.getByText(/5-fold leave-speakers-out/i)).toBeInTheDocument()
})

test('renders one tab per architecture present in the index', async () => {
  render(<MemoryRouter><Stats /></MemoryRouter>)
  await screen.findByText('68.0%')
  const tabs = screen.getAllByRole('tab')
  expect(tabs).toHaveLength(2)
  expect(screen.getByRole('tab', { name: /CNN from scratch/i })).toHaveAttribute('aria-selected', 'true')
  expect(screen.getByRole('tab', { name: /Fully connected/i })).toHaveAttribute('aria-selected', 'false')
})

test('selecting the mlp tab switches the language options to English and loads mlp_en', async () => {
  render(<MemoryRouter><Stats /></MemoryRouter>)
  await screen.findByText('68.0%')

  fireEvent.click(screen.getByRole('tab', { name: /Fully connected/i }))

  const languageRadios = await screen.findAllByRole('radio')
  expect(languageRadios).toHaveLength(1)
  expect(languageRadios[0]).toHaveAccessibleName('English')

  expect(await screen.findByText('52.0%')).toBeInTheDocument()                 // UAR for mlp_en
  expect(screen.getByText('55.0%')).toBeInTheDocument()                        // accuracy
})
