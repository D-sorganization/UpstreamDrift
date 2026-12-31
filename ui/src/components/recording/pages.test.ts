import { it, expect, vi } from 'vitest';
import { FramePages, windowSize } from './pages';

function frames(start: number, n: number) {
  return Array.from({ length: n }, (_, i) => ({
    frame_index: start + i,
    timestamp: (start + i) / 360,
    joints: [{ name: 'Head', position: [i, 0, 0], confidence: i === 2 ? 0 : 1, parent: null }],
  }));
}
it('reads one page for simultaneous poses and preserves sample confidence', async () => {
  const fetch = vi.fn(async (start: number, n: number) => frames(start, n));
  const data = new FramePages(240, fetch);
  const [a, b] = await Promise.all([data.load(2), data.load(21)]);
  expect(fetch).toHaveBeenCalledTimes(1);
  expect(a.joints[0].confidence).toBe(0);
  expect(b.frame_index).toBe(21);
  expect(data.get(21)).toBe(b);
  expect(await data.load(2)).toBe(a);
  expect(fetch).toHaveBeenCalledTimes(1);
});
it('clamps the last page and limits retained pages on long recordings', async () => {
  const fetch = vi.fn(async (start: number, n: number) => frames(start, n));
  const data = new FramePages(16 * windowSize + 3, fetch);
  for (let k = 0; k <= 16; k++) await data.load(k * windowSize);
  expect(fetch.mock.calls[16][1]).toBe(3);
  expect(data.get(0)).toBeUndefined();
  expect(data.get(16 * windowSize + 2)?.frame_index).toBe(16 * windowSize + 2);
  expect(data.next(16 * windowSize + 2)).toBe(0);
  expect(data.next(2)).toBe(windowSize);
});
it('retries malformed partial or misindexed responses without polluting a page', async () => {
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(frames(0, 2))
    .mockResolvedValueOnce(frames(1, 4))
    .mockResolvedValueOnce(frames(0, 4));
  const data = new FramePages(4, fetch);
  await expect(data.load(0)).rejects.toThrow();
  expect(data.get(0)).toBeUndefined();
  await expect(data.load(0)).rejects.toThrow();
  expect((await data.load(0)).frame_index).toBe(0);
});
it('cancels replaced work, ignores late responses and releases all references on disposal', async () => {
  let finish!: (value: unknown) => void;
  const fetch = vi
    .fn()
    .mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    )
    .mockResolvedValueOnce(frames(windowSize, windowSize));
  const data = new FramePages(2 * windowSize, fetch);
  const p = data.load(0);
  await data.load(windowSize);
  expect(fetch.mock.calls[0][2].aborted).toBe(true);
  finish(frames(0, windowSize));
  await expect(p).rejects.toThrow();
  expect(data.get(0)).toBeUndefined();
  data.dispose();
  expect(data.get(windowSize)).toBeUndefined();
  await expect(data.load(2)).rejects.toThrow();
});
it('rejects invalid requests before fetching', async () => {
  const fetch = vi.fn();
  const data = new FramePages(5, fetch);
  for (const index of [-1, 5, NaN, 0.4]) await expect(data.load(index)).rejects.toThrow();
  expect(fetch).not.toHaveBeenCalled();
});
