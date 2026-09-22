import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { expect, test, vi } from 'vitest'
import { INDEX, INDEX_TWO_ES, RUN, RUN_ES_B } from '../test/fixtures/stats'
import { fetchIndex } from '../lib/stats'
import Compare from './Compare'

vi.mock('../lib/stats', async (orig) => ({
  ...(await orig<typeof import('../lib/stats')>()),
  fetchIndex: vi.fn(async () => INDEX),
  fetchRun: vi.fn(async (id: string) => (id === 'mlp_es' ? RUN_ES_B : { ...RUN, id })),
}))

const renderCompare = () => render(<MemoryRouter><Compare /></MemoryRouter>)

test('the language segmented control lists English and Spanish', async () => {
  renderCompare()
  const group = await screen.findByRole('radiogroup', { name: /language/i })
  expect(within(group).getByRole('radio', { name: 'English' })).toBeInTheDocument()
  expect(within(group).getByRole('radio', { name: 'Spanish' })).toBeInTheDocument()
})

test('defaults to English and ranks the leaderboard by UAR', async () => {
  renderCompare()
  const leaderboard = await screen.findByRole('list', { name: /leaderboard/i })
  expect(within(leaderboard).getByText('Fully connected')).toBeInTheDocument()
  expect(within(leaderboard).getByText('52.0%')).toBeInTheDocument()
})

test('switching to Spanish shows its leaderboard, class count and speaker-independence note', async () => {
  renderCompare()
  const spanish = await screen.findByRole('radio', { name: 'Spanish' })
  fireEvent.click(spanish)
  const leaderboard = await screen.findByRole('list', { name: /leaderboard/i })
  expect(within(leaderboard).getByText('68.0%')).toBeInTheDocument()
  expect(screen.getByText('3 emotion classes · chance level 33.3%')).toBeInTheDocument()
  expect(screen.getByText(/speaker independence is not guaranteed/i)).toBeInTheDocument()
})

test('the emotion heatmap renders the Spanish emotions and a recall cell', async () => {
  renderCompare()
  fireEvent.click(await screen.findByRole('radio', { name: 'Spanish' }))
  const heatmap = await screen.findByRole('table', { name: /recall per emotion/i })
  expect(within(heatmap).getByText('Anger')).toBeInTheDocument()
  expect(within(heatmap).getByText('Happiness')).toBeInTheDocument()
  expect(within(heatmap).getByText('Sadness')).toBeInTheDocument()
  expect(within(heatmap).getByText('90.0%')).toBeInTheDocument()
})

test('the transfer panel is collapsed by default and contains the cross-lingual matrix', async () => {
  renderCompare()
  const summary = await screen.findByText(/transfer between languages/i)
  const details = summary.closest('details')
  expect(details).not.toBeNull()
  expect(details).not.toHaveAttribute('open')
  expect(within(details as HTMLElement).getByText('30.0%')).toBeInTheDocument()
  expect(within(details as HTMLElement).getByText('–')).toBeInTheDocument()
})

test('the heatmap shows the union of emotions across runs and a dash for a missing cell', async () => {
  vi.mocked(fetchIndex).mockResolvedValueOnce(INDEX_TWO_ES)
  renderCompare()
  const heatmap = await screen.findByRole('table', { name: /recall per emotion/i })
  expect(within(heatmap).getByText('Anger')).toBeInTheDocument()
  expect(within(heatmap).getByText('Happiness')).toBeInTheDocument()
  expect(within(heatmap).getByText('Sadness')).toBeInTheDocument()
  const mlpRow = within(heatmap).getByText('Fully connected').closest('tr') as HTMLElement
  expect(within(mlpRow).getByText('–')).toBeInTheDocument()
})

test('when models in the same language were trained on different class sets, each leaderboard row shows its own class count and chance instead of a shared chance line', async () => {
  vi.mocked(fetchIndex).mockResolvedValueOnce(INDEX_TWO_ES)
  renderCompare()
  const leaderboard = await screen.findByRole('list', { name: /leaderboard/i })
  expect(within(leaderboard).getByText('3 classes · chance 33.3%')).toBeInTheDocument()
  expect(within(leaderboard).getByText('2 classes · chance 50.0%')).toBeInTheDocument()
  expect(screen.queryByText(/emotion classes · chance level/i)).not.toBeInTheDocument()
  expect(screen.getByText(/trained on different class sets/i)).toBeInTheDocument()
})
