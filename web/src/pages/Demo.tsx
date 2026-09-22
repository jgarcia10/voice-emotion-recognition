import { Glass } from '../components/Glass'

export default function Demo({ onEmotion }: { onEmotion: (c?: string) => void }) {
  void onEmotion
  return (
    <Glass>
      <h1>Live demo</h1>
    </Glass>
  )
}
