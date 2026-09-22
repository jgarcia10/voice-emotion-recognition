import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { expect, test, vi } from 'vitest'
import { INDEX, RUN } from '../test/fixtures/stats'
import Stats from './Stats'

vi.mock('../lib/stats', async (orig) => ({
  ...(await orig<typeof import('../lib/stats')>()),
  fetchIndex: vi.fn(async () => INDEX), fetchRun: vi.fn(async () => RUN),
}))

test('shows metrics, the confusion matrix and the speaker-independence caveat', async () => {
  render(<MemoryRouter><Stats /></MemoryRouter>)
  expect(await screen.findByText('68.0%')).toBeInTheDocument()                 // UAR
  expect(screen.getByText(/chance 33.3%/i)).toBeInTheDocument()
  expect(screen.getByRole('table', { name: /confusion matrix/i })).toBeInTheDocument()
  expect(screen.getByText('90')).toBeInTheDocument()
  expect(screen.getByText(/speaker independence is not guaranteed/i)).toBeInTheDocument()
  expect(screen.getByText(/5-fold leave-speakers-out/i)).toBeInTheDocument()
})
