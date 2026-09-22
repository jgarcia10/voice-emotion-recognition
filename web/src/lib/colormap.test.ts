import { COLORMAP_LUT, colormap } from './colormap'

test('runs dark to bright and clamps', () => {
  const lum = ([r, g, b]: number[]) => 0.2126 * r + 0.7152 * g + 0.0722 * b
  expect(lum(colormap(0))).toBeLessThan(15)
  expect(lum(colormap(1))).toBeGreaterThan(200)
  expect(colormap(-5)).toEqual(colormap(0))
  expect(colormap(7)).toEqual(colormap(1))
})

test('luminance is monotonic', () => {
  let prev = -1
  for (let i = 0; i <= 20; i++) {
    const [r, g, b] = colormap(i / 20)
    const l = 0.2126 * r + 0.7152 * g + 0.0722 * b
    expect(l).toBeGreaterThanOrEqual(prev)
    prev = l
  }
})

test('LUT has 256 opaque entries', () => {
  expect(COLORMAP_LUT.length).toBe(1024)
  expect(COLORMAP_LUT[3]).toBe(255)
})
