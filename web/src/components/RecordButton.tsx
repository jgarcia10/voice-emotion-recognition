import { motion, useReducedMotion } from 'framer-motion'
import { useEffect, useState } from 'react'

function tint(hex: string, alpha: number) {
  const h = hex.replace('#', '')
  const r = parseInt(h.slice(0, 2), 16)
  const g = parseInt(h.slice(2, 4), 16)
  const b = parseInt(h.slice(4, 6), 16)
  return `rgba(${r}, ${g}, ${b}, ${alpha})`
}

export function RecordButton({ recording, busy, elapsed, max, analyser, onStart, onStop, glowColor = '#f43f5e' }: {
  recording: boolean; busy: boolean; elapsed: number; max: number
  analyser: AnalyserNode | null; onStart: () => void; onStop: () => void; glowColor?: string
}) {
  const reduced = useReducedMotion()
  const [level, setLevel] = useState(0)
  useEffect(() => {
    if (reduced) return setLevel(0)
    if (!analyser) return setLevel(0)
    const buf = new Uint8Array(analyser.fftSize)
    let raf = 0
    const loop = () => {
      analyser.getByteTimeDomainData(buf)
      let sum = 0
      for (const v of buf) sum += ((v - 128) / 128) ** 2
      setLevel(Math.min(1, Math.sqrt(sum / buf.length) * 4))
      raf = requestAnimationFrame(loop)
    }
    loop()
    return () => cancelAnimationFrame(raf)
  }, [analyser, reduced])

  const R = 54, C = 2 * Math.PI * R
  const instant = { duration: 0 }
  return (
    <div className="relative grid h-36 w-36 place-items-center">
      <motion.div className="absolute inset-0 rounded-full blur-xl" style={{ background: tint(glowColor, 0.3) }}
        animate={{ scale: reduced ? (recording ? 1.1 : 0.8) : recording ? 0.9 + level * 0.9 : 0.8, opacity: recording ? 0.9 : 0.35 }}
        transition={reduced ? instant : { type: 'spring', stiffness: 260, damping: 18 }} />
      <svg viewBox="0 0 120 120" className="absolute inset-0 -rotate-90">
        <circle cx="60" cy="60" r={R} fill="none" stroke="rgba(255,255,255,.12)" strokeWidth="4" />
        <circle cx="60" cy="60" r={R} fill="none" stroke={glowColor} strokeWidth="4" strokeLinecap="round"
          strokeDasharray={C} strokeDashoffset={C * (1 - Math.min(1, elapsed / max))} />
      </svg>
      <motion.button type="button" disabled={busy} onClick={recording ? onStop : onStart} whileTap={{ scale: 0.94 }}
        aria-label={recording ? 'Stop recording' : 'Start recording'}
        className="relative grid h-24 w-24 place-items-center rounded-full border border-white/25 bg-white/10 backdrop-blur-xl disabled:opacity-50">
        <motion.span className="block" style={{ background: glowColor }}
          animate={{ borderRadius: recording ? 8 : 999, width: recording ? 28 : 40, height: recording ? 28 : 40 }}
          transition={reduced ? instant : undefined} />
      </motion.button>
    </div>
  )
}
