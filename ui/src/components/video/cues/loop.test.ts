import { afterEach, expect, it, vi } from 'vitest';
import { repeat } from './loop';

afterEach(() => {
  vi.useRealTimers();
});
function player() {
  vi.useFakeTimers();
  const video = document.createElement('video');
  Object.defineProperty(video, 'duration', { value: 2 });
  vi.spyOn(video, 'play').mockResolvedValue();
  vi.spyOn(video, 'pause').mockImplementation(() => {});
  return video;
}
it('does not play outside a measured interval or seek after disposal', () => {
  const v = player();
  const fail = vi.fn();
  const stop = repeat(v, 0.45, 0.9, fail);
  expect(v.currentTime).toBe(0.45);
  v.currentTime = 0.83;
  vi.advanceTimersByTime(40);
  expect(v.currentTime).toBe(0.83);
  v.currentTime = 0.9;
  vi.advanceTimersByTime(40);
  expect(v.currentTime).toBe(0.45);
  stop();
  v.currentTime = 1;
  vi.advanceTimersByTime(50);
  expect(v.currentTime).toBe(1);
  expect(v.pause).toHaveBeenCalled();
  expect(fail).not.toHaveBeenCalled();
});
it('replays an interval at media end and releases the ended listener', () => {
  const v = player();
  const stop = repeat(v, 1, 2, vi.fn());
  v.currentTime = 2;
  v.dispatchEvent(new Event('ended'));
  expect(v.currentTime).toBe(1);
  expect(v.play).toHaveBeenCalledTimes(2);
  stop();
  v.dispatchEvent(new Event('ended'));
  expect(v.play).toHaveBeenCalledTimes(2);
});
it('ignores obsolete play rejections but surfaces active failures', async () => {
  const v = player(),
    fail = vi.fn();
  vi.mocked(v.play).mockRejectedValue(new Error('unavailable'));
  const stop = repeat(v, 1, 2, fail);
  stop();
  await Promise.resolve();
  expect(fail).not.toHaveBeenCalled();
  repeat(v, 0, 1, fail);
  await Promise.resolve();
  expect(fail).toHaveBeenCalledTimes(1);
  expect(vi.getTimerCount()).toBe(0);
});
it('rejects zero, reversed and out-of-bounds loops', () => {
  const v = player();
  for (const [a, b] of [
    [1, 1],
    [2, 1],
    [NaN, 1],
    [0, 3],
    [-1, 1],
  ])
    expect(() => repeat(v, a, b, vi.fn())).toThrow();
  expect(v.play).not.toHaveBeenCalled();
});
