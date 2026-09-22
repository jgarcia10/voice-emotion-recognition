import { render, screen } from '@testing-library/react'
import { RecordButton } from './RecordButton'

// framer-motion's useReducedMotion() caches its result in a module-level
// singleton the first time any component calls it, so `window.matchMedia`
// must already be mocked before the very first render in this file. This
// test runs first (declaration order) to guarantee that.
test('under prefers-reduced-motion, renders without starting the level rAF loop', () => {
  vi.stubGlobal('matchMedia', (query: string) => ({
    matches: true,
    media: query,
    addEventListener: () => {},
    removeEventListener: () => {},
  }))
  const rafSpy = vi.spyOn(window, 'requestAnimationFrame')
  const analyser = {
    fftSize: 2048,
    getByteTimeDomainData: vi.fn(),
  } as unknown as AnalyserNode

  render(
    <RecordButton
      recording
      busy={false}
      elapsed={0}
      max={8}
      analyser={analyser}
      onStart={() => {}}
      onStop={() => {}}
    />,
  )

  expect(screen.getByRole('button', { name: 'Stop recording' })).toBeInTheDocument()
  expect(rafSpy).not.toHaveBeenCalled()
})

test('renders idle state without errors', () => {
  expect(() =>
    render(
      <RecordButton
        recording={false}
        busy={false}
        elapsed={0}
        max={8}
        analyser={null}
        onStart={() => {}}
        onStop={() => {}}
      />,
    ),
  ).not.toThrow()
  expect(screen.getByRole('button', { name: 'Start recording' })).toBeInTheDocument()
})
