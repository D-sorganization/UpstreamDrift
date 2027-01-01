import { describe, expect, it, vi } from 'vitest';
import {
  capture,
  compare,
  wipePosition,
  delta,
  dimensions,
  sheetLayout,
  type Exposure,
} from './comparison';

const frame = (time: number, w = 720, h = 480): Exposure => ({
  canvas: { width: w, height: h } as HTMLCanvasElement,
  label: '',
  time,
});

describe('Two camera positions', () => {
  it('keeps small clips at source resolution and limits both orientations', () => {
    expect(dimensions(720, 480)).toEqual([720, 480]);
    expect(dimensions(3840, 2160)).toEqual([1440, 810]);
    expect(dimensions(1080, 1920)).toEqual([810, 1440]);
  });

  it.each([
    [0, 3],
    [-1, 3],
    [2, NaN],
    [2, Infinity],
    [1.5, 20],
  ])('rejects unavailable dimensions %d x %d', (w, h) => {
    expect(() => dimensions(w, h)).toThrow();
  });

  it.each([
    { seeking: true },
    { paused: false },
    { readyState: 1 },
    { currentTime: NaN },
    { currentTime: -1 },
    { error: { code: 3 } },
  ])('refuses unsettled video %o', (bad) => {
    const video = {
      paused: true,
      seeking: false,
      readyState: 2,
      currentTime: 1,
      videoWidth: 640,
      videoHeight: 360,
      ...bad,
    } as HTMLVideoElement;
    expect(() => capture(video)).toThrow(/wait|pause|time|frame/i);
  });

  it('retains a signed interval when the coach reverses the comparison', () => {
    expect(delta(1.123, 1.355)).toBe('+232 ms');
    expect(delta(1.355, 1.123)).toBe('−232 ms');
    expect(delta(1.123, 1.123)).toBe('0 ms');
  });

  it('prints within a bounded page and retains the image aspect', () => {
    for (const [w, h] of [
      [1440, 810],
      [720, 720],
      [405, 720],
      [1080, 1440],
      [3840, 2160],
    ]) {
      const { width, height, tiles } = sheetLayout(w, h);
      expect(tiles).toHaveLength(3);
      expect(width * height).toBeLessThanOrEqual(6_000_000);
      for (const { x, y, w: tw, h: th } of tiles) {
        expect(x).toBeGreaterThanOrEqual(0);
        expect(y).toBeGreaterThanOrEqual(0);
        expect(x + tw).toBeLessThanOrEqual(width);
        expect(y + th).toBeLessThanOrEqual(height);
        expect(tw / th).toBeCloseTo(w / h, 2);
      }
    }
  });

  it('refuses to mix mismatched rasters or impossible slider positions', () => {
    const context = { drawImage: vi.fn() } as unknown as CanvasRenderingContext2D;
    const a = frame(0),
      b = frame(1);
    expect(() => compare(context, a, frame(1, 1080), 'wipe', 50)).toThrow(/resolution/);
    for (const v of [NaN, -1, 101, Infinity])
      expect(() => compare(context, a, b, 'blend', v)).toThrow(/percent/i);
    expect(context.drawImage).not.toHaveBeenCalled();
  });

  it('draws both full images at the same origin under the blend without modifying future drawings', () => {
    let opacity = 1;
    const draws: number[] = [];
    const ctx = {
      save: vi.fn(),
      restore: vi.fn(),
      drawImage: vi.fn(() => draws.push(opacity)),
      set globalAlpha(v: number) {
        opacity = v;
      },
    } as unknown as CanvasRenderingContext2D;
    const a = frame(1),
      b = frame(2);
    compare(ctx, a, b, 'blend', 25);
    expect(draws).toEqual([1, 0.25]);
    expect(ctx.drawImage).toHaveBeenNthCalledWith(1, a.canvas, 0, 0);
    expect(ctx.drawImage).toHaveBeenNthCalledWith(2, b.canvas, 0, 0);
    expect(ctx.restore).toHaveBeenCalled();
  });
});

it('places the wipe over image pixels, with side bars excluded and off-canvas drags clamped', () => {
  const box = { left: 40, width: 800, height: 400 };
  expect(wipePosition(box, 400, 400, 340)).toBe(25);
  expect(wipePosition(box, 400, 400, 540)).toBe(75);
  expect(wipePosition(box, 400, 400, 180)).toBe(0);
  expect(wipePosition(box, 400, 400, 900)).toBe(100);
  expect(wipePosition(box, 1200, 400, 240)).toBe(25);
});
