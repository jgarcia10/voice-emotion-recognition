import { afterEach, expect, test, vi } from 'vitest'
import { predict, wake } from './api'

afterEach(() => { vi.restoreAllMocks(); vi.useRealTimers() })

test('predict sends one form field per model and returns JSON', async () => {
  const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({ predictions: [] }), { status: 200 }))
  await predict(new Blob(['x'], { type: 'audio/webm' }), ['a', 'b'])
  const body = fetchMock.mock.calls[0][1]!.body as FormData
  expect(body.getAll('models')).toEqual(['a', 'b'])
  expect(body.get('audio')).toBeInstanceOf(Blob)
})

test('predict surfaces the API error detail', async () => {
  vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({ detail: 'no voiced speech detected' }), { status: 422 }))
  await expect(predict(new Blob(['x']), ['a'])).rejects.toThrow('no voiced speech detected')
})

test('wake retries until healthy and reports waiting', async () => {
  vi.useFakeTimers()
  const fetchMock = vi.spyOn(globalThis, 'fetch')
    .mockRejectedValueOnce(new Error('down'))
    .mockResolvedValue(new Response('{"status":"ok"}', { status: 200 }))
  const waiting = vi.fn()
  const p = wake(waiting)
  await vi.advanceTimersByTimeAsync(3500)
  await p
  expect(waiting).toHaveBeenCalledTimes(1)
  expect(fetchMock).toHaveBeenCalledTimes(2)
})
