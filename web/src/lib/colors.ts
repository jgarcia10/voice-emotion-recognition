export const LANG_COLOR: Record<string, string> = {
  de: '#7c8cff', en: '#22d3ee', es: '#fbbf24', pt: '#84cc16', multi: '#a855f7',
}

export const ARCH_COLOR: Record<string, string> = {
  scratch_cnn: '#7c8cff', resnet_ft: '#22d3ee', dilated_cnn: '#f472b6',
  fusion_cnn: '#a855f7', mlp: '#fbbf24', mlp_ovr: '#84cc16',
}

/** Tints a 6-digit hex color (e.g. "#7c8cff") to an rgba() string at the given alpha.
 *  Anything else (short hex, named colors, already-rgba, ...) is rejected and returns
 *  undefined so the caller falls back to the default. */
export function tint(color: string, alpha: number): string | undefined {
  if (!/^#[0-9a-fA-F]{6}$/.test(color)) return undefined
  const hex = color.slice(1)
  const r = parseInt(hex.slice(0, 2), 16)
  const g = parseInt(hex.slice(2, 4), 16)
  const b = parseInt(hex.slice(4, 6), 16)
  return `rgba(${r}, ${g}, ${b}, ${alpha})`
}
