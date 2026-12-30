import { describe, expect, it } from 'vitest';
import { buildGifClock, locateFrame, warmFrames } from './gifClock';

const clip = {
  schema_version: 'matched-swing-animation/1',
  width: 80,
  height: 60,
  frame_count: 4,
  durations_ms: [40, 100, 120, 20],
};
const all = { first: 0, last: 3 };

describe('GIF presentation time', () => {
  it('uses each original hold duration including the final one', () => {
    const clock = buildGifClock(clip);
    expect(clock.starts).toEqual([0, 40, 140, 260, 280]);
    for (const [elapsed, frame, remaining] of [
      [0, 0, 40],
      [39, 0, 1],
      [40, 1, 100],
      [139.5, 1, 0.5],
      [260, 3, 20],
      [280, 0, 40],
      [280005, 0, 35],
    ]) {
      expect(locateFrame(clock, all, 0, elapsed)).toEqual({ frame, remaining });
    }
  });

  it('recovers after a long delay from any selected starting frame in a partial loop', () => {
    const clock = buildGifClock(clip);
    const loop = { first: 1, last: 2 };
    expect(locateFrame(clock, loop, 2, 119)).toEqual({ frame: 2, remaining: 1 });
    expect(locateFrame(clock, loop, 2, 120)).toEqual({ frame: 1, remaining: 100 });
    expect(locateFrame(clock, loop, 2, 220 * 31 + 158)).toEqual({ frame: 1, remaining: 62 });
  });

  it.each([
    { width: -1 },
    { height: 0 },
    { schema_version: 'old' },
    { durations_ms: [100] },
    { durations_ms: [1, 1, 0, 1] },
    { durations_ms: [1, -1, 2, 1] },
    { durations_ms: [2.5, 2, 3, 2] },
    { durations_ms: [1, 2, NaN, 3] },
    { durations_ms: [1, 2, Number.MAX_SAFE_INTEGER, 1] },
    { frame_count: 0, durations_ms: [] },
  ])('rejects malformed metadata %o', (patch) => {
    expect(() => buildGifClock({ ...clip, ...patch })).toThrow(/animation/i);
  });

  it('rejects invalid bounds and elapsed times', () => {
    const clock = buildGifClock(clip);
    expect(() => locateFrame(clock, all, 4, 0)).toThrow();
    expect(() => locateFrame(clock, { first: 1, last: 4 }, 2, 10)).toThrow();
    expect(() => locateFrame(clock, all, 1, -1)).toThrow();
    expect(() => locateFrame(clock, all, 0, Infinity)).toThrow();
  });

  it('loads only the current frame when paused and wraps a bounded lookahead inside the selected loop', () => {
    expect(warmFrames(3, all, false)).toEqual([3]);
    expect(warmFrames(2, { first: 1, last: 2 }, true)).toEqual([2, 1]);
    expect(warmFrames(699, { first: 20, last: 700 }, true)).toEqual([699, 700, 20, 21, 22, 23]);
  });
});
