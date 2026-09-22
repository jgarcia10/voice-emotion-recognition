import { render, screen, within } from '@testing-library/react'
import { expect, test, vi } from 'vitest'
import { INDEX } from '../test/fixtures/stats'
import Compare from './Compare'

vi.mock('../lib/stats', async (orig) => ({ ...(await orig<typeof import('../lib/stats')>()), fetchIndex: vi.fn(async () => INDEX) }))

test('grid shows UAR per architecture and language, with missing runs dashed', async () => {
  render(<Compare />)
  const grid = await screen.findByRole('table', { name: /uar by architecture and language/i })
  expect(within(grid).getByText('68.0%')).toBeInTheDocument()
  expect(within(grid).getByText('52.0%')).toBeInTheDocument()
  expect(within(grid).getAllByText('–').length).toBeGreaterThan(0)
  expect(within(grid).getByText('3 classes · chance 33.3%')).toBeInTheDocument()
})

test('flags the non speaker-independent language', async () => {
  render(<Compare />)
  expect(await screen.findByText(/spanish scores are not guaranteed speaker-independent/i)).toBeInTheDocument()
})

test('cross-lingual heatmap renders null as a dash', async () => {
  render(<Compare />)
  const heat = await screen.findByRole('table', { name: /cross-lingual transfer/i })
  expect(within(heat).getByText('30.0%')).toBeInTheDocument()
  expect(within(heat).getByText('–')).toBeInTheDocument()
})
