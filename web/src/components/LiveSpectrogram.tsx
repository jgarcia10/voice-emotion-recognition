import { useReducedMotion } from 'framer-motion'
import { useEffect, useRef } from 'react'
import { COLORMAP_LUT } from '../lib/colormap'

const STEP = 2
const MAX_HZ = 8000
const mel = (hz: number) => 2595 * Math.log10(1 + hz / 700)
const invMel = (m: number) => 700 * (10 ** (m / 2595) - 1)

export function LiveSpectrogram({ analyser, active }: { analyser: AnalyserNode | null; active: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const reducedMotion = useReducedMotion()

  useEffect(() => {
    const canvas = ref.current!
    const ctx = canvas.getContext('2d', { willReadFrequently: false })!
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    const resize = () => {
      canvas.width = Math.round(canvas.clientWidth * dpr)
      canvas.height = Math.round(canvas.clientHeight * dpr)
      ctx.fillStyle = '#04050f'
      ctx.fillRect(0, 0, canvas.width, canvas.height)
    }
    resize()
    const ro = new ResizeObserver(resize)
    ro.observe(canvas)

    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const bins = analyser ? new Uint8Array(analyser.frequencyBinCount) : null
    const hzPerBin = analyser ? analyser.context.sampleRate / analyser.fftSize : 1
    let raf = 0
    let tick = 0

    const draw = () => {
      raf = requestAnimationFrame(draw)
      const { width: w, height: h } = canvas
      if (!w || !h) return
      // The scroll is the recorded signal, not decoration: keep painting real
      // frames while recording even under prefers-reduced-motion. Only the
      // idle shimmer (a purely cosmetic placeholder) is frozen for reduced motion.
      if (reduced && !active) return
      const step = Math.max(1, Math.round(STEP * dpr))
      ctx.drawImage(canvas, -step, 0)
      const col = ctx.createImageData(step, h)
      if (active && analyser && bins) analyser.getByteFrequencyData(bins)
      for (let y = 0; y < h; y++) {
        let v: number
        if (active && bins) {
          const hz = invMel((1 - y / h) * mel(MAX_HZ))
          v = bins[Math.min(bins.length - 1, Math.round(hz / hzPerBin))]
        } else {
          v = 26 + 22 * Math.sin(y / 17 + tick / 40) * Math.sin(tick / 90 + y / 60)
        }
        const o = Math.max(0, Math.min(255, v | 0)) * 4
        for (let x = 0; x < step; x++) col.data.set(COLORMAP_LUT.subarray(o, o + 4), (y * step + x) * 4)
      }
      ctx.putImageData(col, w - step, 0)
      tick++
    }
    raf = requestAnimationFrame(draw)
    return () => { cancelAnimationFrame(raf); ro.disconnect() }
  }, [analyser, active])

  return (
    <div className="relative overflow-hidden rounded-2xl border border-white/10">
      <canvas ref={ref} className="block h-56 w-full sm:h-72" aria-label="Live spectrogram of the microphone signal" role="img" />
      <div className="pointer-events-none absolute inset-y-0 left-0 flex flex-col justify-between p-2 text-[10px] text-white/60">
        <span>8 kHz</span><span>1 kHz</span><span>0</span>
      </div>
      {active && <span className="absolute right-3 top-3 flex items-center gap-2 rounded-full bg-black/40 px-2.5 py-1 text-xs">
        <span className={`h-2 w-2 rounded-full bg-rose-500 ${reducedMotion ? '' : 'animate-pulse'}`} /> LIVE</span>}
    </div>
  )
}
