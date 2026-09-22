import { useCallback, useEffect, useRef, useState } from 'react'

type Status = 'idle' | 'requesting' | 'recording' | 'denied' | 'unsupported'

const MIME = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg;codecs=opus']

export function useRecorder(maxSeconds = 8) {
  const [status, setStatus] = useState<Status>('idle')
  const [blob, setBlob] = useState<Blob | null>(null)
  const [elapsed, setElapsed] = useState(0)
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null)
  const refs = useRef<{ rec?: MediaRecorder; ctx?: AudioContext; stream?: MediaStream; timer?: number }>({})

  const cleanup = useCallback(() => {
    const r = refs.current
    window.clearInterval(r.timer)
    r.stream?.getTracks().forEach((t) => t.stop())
    r.ctx?.close()
    refs.current = {}
    setAnalyser(null)
  }, [])

  const stop = useCallback(() => {
    if (refs.current.rec?.state === 'recording') refs.current.rec.stop()
  }, [])

  const start = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') return setStatus('unsupported')
    setStatus('requesting'); setBlob(null); setElapsed(0)
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
      })
    } catch { return setStatus('denied') }

    const ctx = new AudioContext()
    const node = ctx.createAnalyser()
    node.fftSize = 2048
    node.smoothingTimeConstant = 0
    node.minDecibels = -95
    node.maxDecibels = -20
    ctx.createMediaStreamSource(stream).connect(node)

    const mimeType = MIME.find((m) => MediaRecorder.isTypeSupported(m))
    const rec = new MediaRecorder(stream, mimeType ? { mimeType } : undefined)
    const chunks: BlobPart[] = []
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data)
    rec.onstop = () => { setBlob(new Blob(chunks, { type: rec.mimeType })); setStatus('idle'); cleanup() }

    const t0 = performance.now()
    const timer = window.setInterval(() => {
      const s = (performance.now() - t0) / 1000
      setElapsed(s)
      if (s >= maxSeconds) stop()
    }, 100)

    refs.current = { rec, ctx, stream, timer }
    setAnalyser(node)
    rec.start()
    setStatus('recording')
  }, [cleanup, maxSeconds, stop])

  useEffect(() => cleanup, [cleanup])

  return { status, start, stop, analyser, blob, elapsed, reset: () => setBlob(null) }
}
