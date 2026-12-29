import { describe, expect, it } from 'vitest';
import { cropWindow, pointerTarget } from './window';

describe('fixed point in a decoded image', () => {
  it('maps a pointer through the actual displayed rectangle, clamping captured drags', () => {
    const box = { left: 50, top: 10, width: 320, height: 180 };
    expect(pointerTarget(box, 130, 145)).toEqual({ x: 0.25, y: 0.75 });
    expect(pointerTarget(box, -30, 260)).toEqual({ x: 0, y: 1 });
    expect(pointerTarget({ ...box, width: 0 }, 0, 0)).toBeNull();
  });

  it('uses the shorter intrinsic dimension and preserves square pixels', () => {
    expect(cropWindow(1920, 1080, { x: 0.5, y: 0.5 }, 3))
      .toEqual({ left: 780, top: 360, size: 360, targetX: 0.5, targetY: 0.5 });
    expect(cropWindow(1080, 1920, { x: 1, y: 0 }, 2))
      .toEqual({ left: 540, top: 0, size: 540, targetX: 1, targetY: 0 });
  });

  it('keeps every crop inside the image and the same point at all zoom levels', () => {
    for (const [w, h] of [[641, 479], [153, 2000], [1080, 1080]]) {
      for (const x of [0, 0.01, 0.49, 0.97, 1]) {
        for (const y of [0, 0.22, 0.6, 1]) {
          for (const zoom of [1, 2, 3, 8]) {
            const { left, top, size, targetX, targetY } = cropWindow(w, h, { x, y }, zoom);
            expect(Math.min(left, top)).toBeGreaterThanOrEqual(0);
            expect(left + size).toBeLessThanOrEqual(w);
            expect(top + size).toBeLessThanOrEqual(h);
            expect(left + size * targetX).toBeCloseTo(x * w, 9);
            expect(top + size * targetY).toBeCloseTo(y * h, 9);
          }
        }
      }
    }
  });

  it.each([[0, 1, 2], [1, NaN, 2], [1, 1, 0], [1, 1, Infinity]])(
    'refuses unreliable geometry', (w, h, zoom) => {
      expect(() => cropWindow(w, h, { x: 0.5, y: 0.5 }, zoom)).toThrow(RangeError);
    },
  );
});
