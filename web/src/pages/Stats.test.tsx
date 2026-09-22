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

test('loads the run named by ?arch=&language= in the URL on first load', async () => {
  render(<MemoryRouter initialEntries={['/stats?arch=mlp&language=en']}><Stats /></MemoryRouter>)
  expect(await screen.findByText('52.0%')).toBeInTheDocument()                 // UAR for mlp_en
  expect(screen.getByRole('tab', { name: /Fully connected/i })).toHaveAttribute('aria-selected', 'true')
  expect(screen.getByRole('radio', { name: 'English' })).toHaveAttribute('aria-checked', 'true')
})

test('while a newly selected architecture is loading, the previous run is not shown', async () => {
  const { fetchRun } = await import('../lib/stats')
  let first = true
  let resolveMlp: (r: typeof MLP_RUN) => void = () => {}
  vi.mocked(fetchRun).mockImplementation((id: string) => {
    if (first) { first = false; return Promise.resolve(id === 'mlp_en' ? MLP_RUN : RUN) }
    return new Promise((resolve) => { resolveMlp = resolve })
  })

  render(<MemoryRouter><Stats /></MemoryRouter>)
  await screen.findByText('68.0%')                                            // initial scratch_cnn_es UAR

  fireEvent.click(screen.getByRole('tab', { name: /Fully connected/i }))      // switch to mlp_en (stays pending)

  expect(await screen.findByRole('status')).toHaveTextContent(/loading/i)
  expect(screen.queryByText('68.0%')).not.toBeInTheDocument()                 // old run is not shown while loading
  expect(screen.getByRole('tab', { name: /Fully connected/i })).toHaveAttribute('aria-selected', 'true')

  resolveMlp(MLP_RUN)
  expect(await screen.findByText('52.0%')).toBeInTheDocument()                // new run's UAR
})

test('a stale run response does not clobber a later selection (stale-response guard)', async () => {
  const { fetchRun } = await import('../lib/stats')
  let first = true
  let resolveMlp: (r: typeof MLP_RUN) => void = () => {}
  let resolveScratchAgain: (r: typeof RUN) => void = () => {}
  vi.mocked(fetchRun).mockImplementation((id: string) => {
    if (first) { first = false; return Promise.resolve(id === 'mlp_en' ? MLP_RUN : RUN) }  // initial load
    if (id === 'mlp_en') return new Promise((resolve) => { resolveMlp = resolve })          // 2nd switch, pending
    return new Promise((resolve) => { resolveScratchAgain = resolve })                      // 3rd switch, pending
  })

  render(<MemoryRouter><Stats /></MemoryRouter>)
  await screen.findByText('68.0%')                                            // initial scratch_cnn_es

  fireEvent.click(screen.getByRole('tab', { name: /Fully connected/i }))      // switch 1: request mlp_en (stays pending)
  await screen.findByRole('radio', { name: 'English' })
  fireEvent.click(screen.getByRole('tab', { name: /CNN from scratch/i }))     // switch 2: request scratch_cnn_es again (stays pending)

  // Resolve the later request (switch 2, scratch_cnn_es) before the earlier, now-stale one (switch 1, mlp_en).
  resolveScratchAgain(RUN)
  await screen.findByText('68.0%')
  resolveMlp(MLP_RUN)

  expect(screen.getByText('68.0%')).toBeInTheDocument()                       // still the later selection
  expect(screen.queryByText('52.0%')).not.toBeInTheDocument()                 // the stale response was ignored
})
