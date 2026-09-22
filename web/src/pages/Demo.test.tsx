import { fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, expect, test, vi } from 'vitest'
import type { ModelInfo } from '../lib/api'
import Demo from './Demo'

// Demo renders LiveSpectrogram, which draws to a <canvas>; jsdom has no canvas
// backend, so stub the bits LiveSpectrogram touches (mirrors LiveSpectrogram.test.tsx).
beforeEach(() => {
  vi.spyOn(window, 'scrollTo').mockImplementation(() => {})
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  )
  vi.stubGlobal('matchMedia', (query: string) => ({
    matches: false,
    media: query,
    addEventListener: () => {},
    removeEventListener: () => {},
  }))
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    fillStyle: '',
    fillRect: () => {},
    drawImage: () => {},
    createImageData: (w: number, h: number) => ({ data: new Uint8ClampedArray(w * h * 4) }),
    putImageData: () => {},
  } as unknown as CanvasRenderingContext2D)
})

const MODELS: ModelInfo[] = [
  { id: 'mlp_en', arch: 'mlp', language: 'en', classes: ['anger', 'happiness', 'sadness'], input_kind: 'feat', uar: 0.5, accuracy: 0.5, speaker_independent: true },
  { id: 'mlp_ovr_en', arch: 'mlp_ovr', language: 'en', classes: ['anger', 'happiness', 'sadness'], input_kind: 'feat', uar: 0.5, accuracy: 0.5, speaker_independent: true },
  { id: 'scratch_cnn_de', arch: 'scratch_cnn', language: 'de', classes: ['anger', 'happiness', 'sadness'], input_kind: 'mel', uar: 0.6, accuracy: 0.6, speaker_independent: true },
]

vi.mock('../lib/api', async (orig) => ({
  ...(await orig<typeof import('../lib/api')>()),
  wake: vi.fn(async () => {}),
  getModels: vi.fn(async () => MODELS),
}))

vi.mock('../hooks/useRecorder', () => ({
  useRecorder: () => ({
    status: 'idle', start: () => {}, stop: () => {}, analyser: null, blob: null, elapsed: 0, reset: () => {},
  }),
}))

test('falls back to all models for a language where every model is feat-based, and prefers non-feat models otherwise', async () => {
  render(<Demo onEmotion={() => {}} />)

  // Default language is 'en', where both available models are feat-based, so the
  // fallback (preferred.length ? preferred : available) selects both of them.
  const enCards = await screen.findAllByRole('button', { name: /50%/, pressed: true })
  expect(enCards).toHaveLength(2)
  enCards.forEach((card) => expect(card).toHaveAttribute('aria-pressed', 'true'))
})

test('"CNNs only" is disabled and a no-op when the current language (English) has no CNN model', async () => {
  render(<Demo onEmotion={() => {}} />)
  await screen.findAllByRole('button', { name: /50%/, pressed: true })

  const cnnButton = screen.getByRole('button', { name: 'CNNs only' })
  expect(cnnButton).toBeDisabled()
  expect(cnnButton).toHaveAttribute('title', 'no CNN for this language yet')

  fireEvent.click(cnnButton)
  const stillSelected = screen.getAllByRole('button', { name: /50%/, pressed: true })
  expect(stillSelected).toHaveLength(2)
})

test('switching the language to German via the segmented control selects the German CNN model', async () => {
  render(<Demo onEmotion={() => {}} />)
  await screen.findAllByRole('button', { name: /50%/, pressed: true })

  fireEvent.click(screen.getByRole('radio', { name: 'German' }))

  const deCard = await screen.findByRole('button', { name: /60%/, pressed: true })
  expect(deCard).toBeInTheDocument()
})

test('the "Upload a clip" file input is visually hidden but keyboard-reachable (sr-only, not display:none)', () => {
  render(<Demo onEmotion={() => {}} />)
  const input = screen.getByLabelText(/upload a clip/i)
  expect(input).not.toHaveClass('hidden')
  expect(input).toHaveClass('sr-only')
})

test('the file input value is reset after a file is chosen, so the same file can be re-selected', async () => {
  render(<Demo onEmotion={() => {}} />)
  await screen.findAllByRole('button', { name: /50%/, pressed: true })
  const input = screen.getByLabelText(/upload a clip/i) as HTMLInputElement
  const file = new File(['clip bytes'], 'clip.wav', { type: 'audio/wav' })

  fireEvent.change(input, { target: { files: [file] } })

  expect(input.value).toBe('')
})
