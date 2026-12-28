import { describe, it, expect } from 'vitest';
import { lineTransform, sequence, paint, columnAt, rows, type Slice } from './strip';

const slice = (seconds: number, presented: number, r = 0, g = 0, b = 0): Slice => {
  const pixels = new Uint8ClampedArray(rows * 4);
  for (let i = 0; i < rows; i++) pixels.set([r, g, b, 255], 4 * i);
  return { seconds, presented, pixels };
};

describe('Line motion strip', () => {
  it('maps the guide endpoints to the top and bottom of a one-pixel column in either direction', () => {
    for (const [x, y, u, v] of [
      [15, 23, 55, 52],
      [30, 55, 31, 26],
      [1, 40, 76, 40],
      [13, 51, 13, 16],
    ]) {
      const [a, b, c, d, e, f] = lineTransform({ width: 80, height: 60 }, [x, y], [u, v]);
      expect(a * x + c * y + e).toBeCloseTo(0.5);
      expect(a * u + c * v + e).toBeCloseTo(0.5);
      expect(b * x + d * y + f).toBeCloseTo(0);
      expect(b * u + d * v + f).toBeCloseTo(rows);
      expect(Math.hypot(a, c)).toBeCloseTo(1);
    }
  });
  it('samples edge guides on the last pixel center and refuses invalid geometry', () => {
    const [a, , c, , e] = lineTransform({ width: 80, height: 60 }, [80, 0], [80, 60]);
    expect(a * 79.5 + c * 10 + e).toBeCloseTo(0.5);
    for (const x of [-1, 81, NaN, Infinity])
      expect(() => lineTransform({ width: 80, height: 60 }, [x, 0], [50, 40])).toThrow();
    expect(() => lineTransform({ width: 80, height: 60 }, [1, 1], [1, 2])).toThrow();
  });
  it('uses recorded timestamps, counts missed submissions and leaves one separator per break', () => {
    const frames = [
      slice(1, 310, 20, 25, 140),
      slice(1.033, 311, 47, 7, 60),
      slice(1.091, 315, 170, 45, 220),
    ];
    const strip = sequence(frames);
    expect(strip.missed).toBe(3);
    expect(strip.positions).toEqual([0, 1, 3]);
    expect(strip.width).toBe(4);
    expect(columnAt(strip, 0)).toBe(0);
    expect(columnAt(strip, 0.51)).toBe(1);
    expect(columnAt(strip, 1)).toBe(2);
    const original = paint(strip, false),
      change = paint(strip, true);
    for (const y of [0, rows - 1]) {
      const start = 4 * y * strip.width;
      expect(Array.from(original.slice(start, start + 8))).toEqual([
        20, 25, 140, 255, 47, 7, 60, 255,
      ]);
      expect(Array.from(change.slice(start, start + 8))).toEqual([0, 0, 0, 255, 27, 18, 80, 255]);
      expect(change[start + 11]).toBe(0);
      expect(Array.from(change.slice(start + 12, start + 16))).toEqual([150, 20, 80, 255]);
    }
    expect(frames[0].pixels[0]).toBe(20);
  });
  it('rejects invalid or unordered samples without filling them', () => {
    const a = slice(0.1, 4);
    for (const b of [
      slice(0.1, 5),
      slice(0.09, 5),
      slice(0.12, 4),
      slice(0.12, 4.5),
      slice(NaN, 6),
      { ...slice(0.11, 5), pixels: new Uint8ClampedArray(3) },
    ])
      expect(() => sequence([a, b])).toThrow();
    expect(() => sequence([a])).toThrow();
    expect(() => sequence(Array.from({ length: 601 }, (_, i) => slice(i, i + 1)))).toThrow();
  });
});
