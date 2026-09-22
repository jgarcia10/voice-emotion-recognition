import { EMOTIONS, emotionColor } from './emotions'

test('every unified label has a distinct colour', () => {
  const labels = ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral', 'boredom', 'calm']
  expect(Object.keys(EMOTIONS).sort()).toEqual([...labels].sort())
  expect(new Set(labels.map(emotionColor)).size).toBe(labels.length)
})

test('unknown label falls back to slate', () => {
  expect(emotionColor('confusion')).toBe('#94a3b8')
})
