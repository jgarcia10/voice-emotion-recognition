import { Glass } from '../components/Glass'
import { LiveSpectrogram } from '../components/LiveSpectrogram'
import { RecordButton } from '../components/RecordButton'
import { useRecorder } from '../hooks/useRecorder'

const MAX_SECONDS = 8

export default function Demo({ onEmotion }: { onEmotion: (c?: string) => void }) {
  void onEmotion
  const { status, start, stop, analyser, elapsed } = useRecorder(MAX_SECONDS)
  const recording = status === 'recording'

  return (
    <Glass>
      <h1>Live demo</h1>
      <div className="mt-6 flex flex-col items-center gap-6">
        <LiveSpectrogram analyser={analyser} active={recording} />
        <RecordButton
          recording={recording}
          busy={status === 'requesting'}
          elapsed={elapsed}
          max={MAX_SECONDS}
          analyser={analyser}
          onStart={start}
          onStop={stop}
        />
        {status === 'denied' && <p className="text-sm text-rose-400">Microphone access was denied.</p>}
        {status === 'unsupported' && <p className="text-sm text-rose-400">Recording isn't supported in this browser.</p>}
      </div>
    </Glass>
  )
}
