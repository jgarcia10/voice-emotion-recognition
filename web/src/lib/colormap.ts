const STOPS: [number, number, number][] = [
  [4, 5, 18], [48, 18, 96], [122, 30, 126], [196, 60, 110], [247, 120, 80], [253, 190, 110], [252, 250, 210],
]

export function colormap(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t)) * (STOPS.length - 1)
  const i = Math.min(STOPS.length - 2, Math.floor(x))
  const f = x - i
  return [0, 1, 2].map((k) => Math.round(STOPS[i][k] + (STOPS[i + 1][k] - STOPS[i][k]) * f)) as [number, number, number]
}

export const COLORMAP_LUT = (() => {
  const lut = new Uint8ClampedArray(256 * 4)
  for (let i = 0; i < 256; i++) lut.set([...colormap(i / 255), 255], i * 4)
  return lut
})()
