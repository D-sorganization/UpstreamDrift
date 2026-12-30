import { afterEach, expect, it, vi } from 'vitest';
import { reviewClock } from './reviewClock';
import { pairTransport } from './pairTransport';

afterEach(() => {
  vi.unstubAllGlobals();
});

function transport() {
  let tick!: () => void;
  vi.stubGlobal(
    'requestAnimationFrame',
    vi.fn((cb: () => void) => {
      tick = cb;
      return 1;
    }),
  );
  vi.stubGlobal('cancelAnimationFrame', vi.fn());
  const media = () => ({
    currentTime: 0,
    playbackRate: 1,
    ended: false,
    paused: false,
    seeking: false,
    play: vi.fn().mockResolvedValue(undefined),
    pause: vi.fn(),
  });
  const a = media(),
    b = media();
  const clock = reviewClock({ mark: 1, duration: 5 }, { mark: 3, duration: 4 });
  const update = vi.fn();
  const pair = pairTransport(a, b, clock, update);
  return { a, b, pair, update, frame: () => tick() };
}

it('repairs drift on the secondary clock and pauses at the shorter end', async () => {
  const { a, b, pair, update, frame } = transport();
  pair.seek(-0.5);
  expect([a.currentTime, b.currentTime]).toEqual([0.5, 2.5]);
  await pair.play(0.5);
  a.currentTime = 1.75;
  b.currentTime = 3.5;
  frame();
  expect(b.currentTime).toBe(3.75);
  expect(update).toHaveBeenLastCalledWith({ offset: 0.75, playing: true });
  a.currentTime = 2.005;
  frame();
  expect([a.currentTime, b.currentTime]).toEqual([2, 4]);
  expect(update).toHaveBeenLastCalledWith({ offset: 1, playing: false });
  expect(a.pause).toHaveBeenCalled();
  expect(b.pause).toHaveBeenCalled();
  await pair.play(0.25);
  expect([a.currentTime, b.currentTime]).toEqual([0, 2]);
});

it('an older play promise cannot restart playback after the user seeks', async () => {
  const { a, pair, update } = transport();
  let finish!: () => void;
  a.play.mockReturnValueOnce(
    new Promise<void>((resolve) => {
      finish = resolve;
    }),
  );
  const promise = pair.play(1);
  pair.seek(-0.25);
  finish();
  await promise;
  expect(update).toHaveBeenLastCalledWith({ offset: -0.25, playing: false });
  expect(requestAnimationFrame).not.toHaveBeenCalled();
});
