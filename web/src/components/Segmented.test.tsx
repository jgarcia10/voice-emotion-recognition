import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'
import { Segmented } from './Segmented'

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.restoreAllMocks() })

const options = [
  { value: 'a', label: 'Option A' },
  { value: 'b', label: 'Option B', color: '#f43f5e' },
  { value: 'c', label: 'Option C' },
]

test('renders one radio button per option', () => {
  render(<Segmented options={options} value="a" onChange={() => {}} ariaLabel="Choose" />)
  expect(screen.getAllByRole('radio')).toHaveLength(3)
})

test('selected option has aria-checked="true" and the rest "false"', () => {
  render(<Segmented options={options} value="b" onChange={() => {}} ariaLabel="Choose" />)
  expect(screen.getByRole('radio', { name: 'Option A' })).toHaveAttribute('aria-checked', 'false')
  expect(screen.getByRole('radio', { name: 'Option B' })).toHaveAttribute('aria-checked', 'true')
  expect(screen.getByRole('radio', { name: 'Option C' })).toHaveAttribute('aria-checked', 'false')
})

test('clicking an option calls onChange with its value', () => {
  const onChange = vi.fn()
  render(<Segmented options={options} value="a" onChange={onChange} ariaLabel="Choose" />)
  fireEvent.click(screen.getByRole('radio', { name: 'Option C' }))
  expect(onChange).toHaveBeenCalledWith('c')
})

test('ArrowRight moves selection to the next option', () => {
  const onChange = vi.fn()
  render(<Segmented options={options} value="a" onChange={onChange} ariaLabel="Choose" />)
  fireEvent.keyDown(screen.getByRole('radio', { name: 'Option A' }), { key: 'ArrowRight' })
  expect(onChange).toHaveBeenCalledWith('b')
})

test('ArrowRight moves DOM focus to the newly selected radio', () => {
  render(<Segmented options={options} value="a" onChange={() => {}} ariaLabel="Choose" />)
  screen.getByRole('radio', { name: 'Option A' }).focus()
  fireEvent.keyDown(screen.getByRole('radio', { name: 'Option A' }), { key: 'ArrowRight' })
  expect(document.activeElement).toBe(screen.getByRole('radio', { name: 'Option B' }))
})

test('two Segmented instances on one page each have exactly one thumb', () => {
  render(
    <>
      <Segmented options={options} value="a" onChange={() => {}} ariaLabel="First" />
      <Segmented options={options} value="b" onChange={() => {}} ariaLabel="Second" />
    </>,
  )
  expect(screen.getAllByTestId('segmented-thumb')).toHaveLength(2)
})

test('ArrowLeft wraps around to the previous (last) option', () => {
  const onChange = vi.fn()
  render(<Segmented options={options} value="a" onChange={onChange} ariaLabel="Choose" />)
  fireEvent.keyDown(screen.getByRole('radio', { name: 'Option A' }), { key: 'ArrowLeft' })
  expect(onChange).toHaveBeenCalledWith('c')
})

test('renders without error when prefers-reduced-motion is set', () => {
  vi.stubGlobal('matchMedia', (query: string) => ({
    matches: true,
    media: query,
    addEventListener: () => {},
    removeEventListener: () => {},
  }))
  expect(() => render(<Segmented options={options} value="a" onChange={() => {}} ariaLabel="Choose" />)).not.toThrow()
})
