import { motion, useReducedMotion } from 'framer-motion'
import { useEffect, useRef } from 'react'
import { COLORMAP_LUT } from '../lib/colormap'

export function MelHeatmap({ data }: { data: number[][] }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const reduceMotion = useReducedMotion()
  useEffect(() => {
    const rows = data.length, cols = data[0]?.length ?? 0
    if (!rows || !cols) return
    const canvas = ref.current!
    canvas.width = cols; canvas.height = rows
    const img = new ImageData(cols, rows)
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const t = Math.max(0, Math.min(255, Math.round(((data[r][c] + 2) / 4.5) * 255)))   // standardised dB, ~[-2, 2.5]
      img.data.set(COLORMAP_LUT.subarray(t * 4, t * 4 + 4), ((rows - 1 - r) * cols + c) * 4)
    }
    canvas.getContext('2d')!.putImageData(img, 0, 0)
  }, [data])
  return (
    <motion.div className="overflow-hidden rounded-xl border border-white/10"
      initial={reduceMotion ? false : { clipPath: 'inset(0 100% 0 0)' }} animate={{ clipPath: 'inset(0 0% 0 0)' }}
      transition={reduceMotion ? { duration: 0 } : { duration: 0.9, ease: 'easeOut' }}>
      <canvas ref={ref} className="block h-40 w-full" style={{ imageRendering: 'pixelated' }}
        role="img" aria-label="Log-mel spectrogram used as model input" />
    </motion.div>
  )
}
