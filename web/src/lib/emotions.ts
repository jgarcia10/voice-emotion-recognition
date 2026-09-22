export const EMOTIONS: Record<string, { label: string; color: string }> = {
  anger: { label: 'Anger', color: '#f43f5e' },
  disgust: { label: 'Disgust', color: '#84cc16' },
  fear: { label: 'Fear', color: '#a855f7' },
  happiness: { label: 'Happiness', color: '#fbbf24' },
  sadness: { label: 'Sadness', color: '#3b82f6' },
  surprise: { label: 'Surprise', color: '#22d3ee' },
  neutral: { label: 'Neutral', color: '#cbd5e1' },
  boredom: { label: 'Boredom', color: '#a1887f' },
  calm: { label: 'Calm', color: '#2dd4bf' },
}

export const emotionColor = (label: string) => EMOTIONS[label]?.color ?? '#94a3b8'
export const emotionLabel = (label: string) => EMOTIONS[label]?.label ?? label
