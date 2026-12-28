import { expect, it } from 'vitest';
import { locate } from './playback';

const poses = [0.1, 0.15, 0.32].map((timestamp) => ({ timestamp, confidence: 0.88 }));

it('selects the earlier pose at an exact midpoint and includes the tolerance boundary', () => {
  expect(locate(poses, 0.125, 25)).toMatchObject({ index: 0, next: 1, previous: -1 });
  expect(locate(poses, 0.125, 8)).toMatchObject({ index: -1, next: 1, previous: 0 });
});

it('handles empty and singleton previews without extrapolating', () => {
  expect(locate([], 0, 50).index).toBe(-1);
  expect(locate(poses.slice(0, 1), 1, 50)).toMatchObject({ index: -1, previous: 0, next: 1 });
});

it('agrees with a linear reference over sparse, non-uniform detections', () => {
  for (let ms = 0; ms <= 440; ms++) {
    const nearest = [100, 150, 320].map((t) => Math.abs(t - ms));
    const dt = Math.min(...nearest);
    const expected = nearest.indexOf(dt);
    const cursor = locate(poses, ms / 1000, 25);
    expect(cursor.nearest).toBe(expected);
    expect(cursor.index).toBe(dt <= 25 ? expected : -1);
  }
});
