import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'
import { ArchTabs } from './ArchTabs'

afterEach(() => cleanup())

const options = [
  { value: 'scratch_cnn', label: 'CNN from scratch', count: 2 },
  { value: 'mlp', label: 'Fully connected', count: 1 },
  { value: 'resnet_ft', label: 'Fine-tuned ResNet-18', count: 3 },
]

test('renders one tab per option with a role of tablist', () => {
  render(<ArchTabs options={options} value="scratch_cnn" onChange={() => {}} ariaLabel="Architecture" />)
  expect(screen.getByRole('tablist', { name: 'Architecture' })).toBeInTheDocument()
  expect(screen.getAllByRole('tab')).toHaveLength(3)
})

test('the selected tab has aria-selected="true" and the rest "false"', () => {
  render(<ArchTabs options={options} value="mlp" onChange={() => {}} ariaLabel="Architecture" />)
  expect(screen.getByRole('tab', { name: /CNN from scratch/i })).toHaveAttribute('aria-selected', 'false')
  expect(screen.getByRole('tab', { name: /Fully connected/i })).toHaveAttribute('aria-selected', 'true')
  expect(screen.getByRole('tab', { name: /Fine-tuned ResNet-18/i })).toHaveAttribute('aria-selected', 'false')
})

test('each tab shows a count badge', () => {
  render(<ArchTabs options={options} value="scratch_cnn" onChange={() => {}} ariaLabel="Architecture" />)
  expect(screen.getByRole('tab', { name: /CNN from scratch/i })).toHaveTextContent('2')
  expect(screen.getByRole('tab', { name: /Fully connected/i })).toHaveTextContent('1')
})

test('clicking a tab calls onChange with its value', () => {
  const onChange = vi.fn()
  render(<ArchTabs options={options} value="scratch_cnn" onChange={onChange} ariaLabel="Architecture" />)
  fireEvent.click(screen.getByRole('tab', { name: /Fully connected/i }))
  expect(onChange).toHaveBeenCalledWith('mlp')
})

test('ArrowRight moves selection to the next tab', () => {
  const onChange = vi.fn()
  render(<ArchTabs options={options} value="scratch_cnn" onChange={onChange} ariaLabel="Architecture" />)
  fireEvent.keyDown(screen.getByRole('tab', { name: /CNN from scratch/i }), { key: 'ArrowRight' })
  expect(onChange).toHaveBeenCalledWith('mlp')
})

test('ArrowLeft wraps around to the previous (last) tab', () => {
  const onChange = vi.fn()
  render(<ArchTabs options={options} value="scratch_cnn" onChange={onChange} ariaLabel="Architecture" />)
  fireEvent.keyDown(screen.getByRole('tab', { name: /CNN from scratch/i }), { key: 'ArrowLeft' })
  expect(onChange).toHaveBeenCalledWith('resnet_ft')
})
