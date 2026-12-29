import { expect, it } from 'vitest';
import { appearance, DEFAULT_MARKERS } from './markerStyle';

const arm = [
  { name: 'Chest', parent: null },
  { name: 'Upper', parent: 'Chest' },
  { name: 'Elbow', parent: 'Upper' },
  { name: 'Wrist', parent: 'Elbow' },
  { name: 'Thumb', parent: 'Wrist' },
  { name: 'Other', parent: null },
];
const focus = { ...DEFAULT_MARKERS, focus: 'Elbow' };

it('preserves the original marker and connection values including low confidence', () => {
  const view = appearance(arm, DEFAULT_MARKERS);
  expect(view.marker('Wrist', 0.5)).toMatchObject({ color: '#60a5fa', radius: 0.03, opacity: 0.7 });
  expect(view.link('Wrist', 0)).toMatchObject({ color: '#3b82f6', width: 2, opacity: 0.3 });
  expect(view.marker('Elbow', 1).radius).toBe(0.04);
  expect(view.link('Elbow', 1).opacity).toBe(1);
});

it('highlights only the parent and immediate children and their two incident edges', () => {
  const view = appearance(arm, focus);
  expect([...view.neighbors].sort()).toEqual(['Upper', 'Wrist']);
  const active = view.marker('Elbow', 1);
  const neighbor = view.marker('Upper', 1);
  const far = view.marker('Thumb', 1);
  expect(active.radius).toBeGreaterThan(neighbor.radius);
  expect(active.color).not.toBe(neighbor.color);
  expect(neighbor.opacity).toBeGreaterThan(far.opacity);
  expect(view.marker('Wrist', 1)).toEqual(neighbor);
  expect(view.marker('Chest', 1)).toEqual(far);
  expect(view.link('Elbow', 1)).toEqual(view.link('Wrist', 1));
  expect(view.link('Wrist', 1).width).toBeGreaterThan(view.link('Upper', 1).width);
  expect(view.link('Thumb', 1)).toEqual(view.link('Upper', 1));
});

it('respects confidence and lets coaches reduce sphere size without changing link widths', () => {
  const base = appearance(arm, focus);
  const small = appearance(arm, { ...focus, size: 0.4, dim: false });
  expect(small.marker('Elbow', 1).radius).toBeCloseTo(base.marker('Elbow', 1).radius * 0.4);
  expect(small.marker('Elbow', 0).opacity).toBeLessThan(small.marker('Elbow', 1).opacity);
  expect(small.marker('Thumb', 1).opacity).toBe(1);
  expect(small.link('Wrist', 1)).toEqual(base.link('Wrist', 1));
  expect(appearance(arm, { ...focus, width: 4 }).link('Wrist', 1).width).toBeGreaterThan(
    small.link('Wrist', 1).width,
  );
});

it('handles isolated labels literally without guessing handedness or inventing a link', () => {
  const view = appearance([{ name: '__proto__', parent: null }], { ...focus, focus: '__proto__' });
  expect(view.neighbors.size).toBe(0);
  expect(view.marker('__proto__', 1).radius).toBeGreaterThan(0.04);
  expect(() => appearance(arm, { ...focus, focus: 'elbow' })).toThrow();
  for (const value of [0, -1, NaN, Infinity, 1e6]) {
    expect(() => appearance(arm, { ...focus, size: value })).toThrow();
    expect(() => appearance(arm, { ...focus, width: value })).toThrow();
  }
});
