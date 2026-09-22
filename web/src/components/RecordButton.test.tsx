import { render, screen } from '@testing-library/react'
import { RecordButton } from './RecordButton'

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
