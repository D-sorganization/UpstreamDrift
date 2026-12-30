import { describe, expect, it } from 'vitest';
import { cohort, contrast, measure, parseLibrary, type Observation } from './tempo';

const sample: Observation = {
  player: 'p1',
  source: 's1',
  club: 'driver',
  mode: 'real-time',
  address: 20,
  top: 50,
  contact: 60,
  step: 1,
};
const library = (rows: unknown[]) =>
  JSON.stringify({ schema: 'tempo-library/1', title: 'Practice', rows });

describe('coaching marks', () => {
  it('uses elapsed time and exhaustively bounds independent one-step changes', () => {
    const result = measure(sample);
    expect(result.ratio).toBe(3);
    expect(result.topFraction).toBe(0.75);
    const alternatives: number[] = [];
    for (const a of [-1, 0, 1])
      for (const t of [-1, 0, 1])
        for (const c of [-1, 0, 1]) {
          alternatives.push((30 + t - a) / (10 + c - t));
        }
    expect(result.range).toEqual([Math.min(...alternatives), Math.max(...alternatives)]);
  });

  it('honors clip edges and gives the same result for equivalent clocks', () => {
    const frames = { address: 0, top: 30, contact: 40, step: 1 };
    const result = measure(frames, 40);
    expect(result.range).toEqual([28 / 11, 31 / 8]);
    const seconds = measure({ address: 0, top: 0.75, contact: 1, step: 0.025 }, 1);
    expect(seconds.ratio).toBe(result.ratio);
    expect(seconds.range![0]).toBeCloseTo(28 / 11);
    expect(seconds.range![1]).toBeCloseTo(31 / 8);
  });

  it('withholds bounds when the event windows touch', () => {
    expect(measure({ ...sample, top: 58 }).range).toBeNull();
    expect(measure({ ...sample, top: 22 }).range).toBeNull();
    expect(measure({ address: 0, top: 0.3, contact: 0.5, step: 0.1 }).range).toBeNull();
  });

  it.each([
    { top: 60 },
    { top: 10 },
    { contact: 49 },
    { address: -1 },
    { address: NaN },
    { step: 0 },
    { step: Infinity },
    { contact: 1e308, top: 1e307, step: 1e-30 },
  ])('rejects a malformed or unresolvable clock %j', (edit) => {
    expect(() => measure({ ...sample, ...edit })).toThrow();
  });

  it('rejects an out of clip time', () => {
    expect(() => measure(sample, 59)).toThrow();
    expect(() => measure(sample, NaN)).toThrow();
  });
});

describe('source and player balance', () => {
  const at = (player: string, source: string, ratio: number) => ({
    ...sample,
    player,
    source,
    top: 20 + ratio * 10,
    contact: 30 + ratio * 10,
  });
  const rows = [
    // Player a has source medians 4 and 6, giving 5. Pooling all four clips gives 4.5.
    at('a', 'v1', 1),
    at('a', 'v1', 4),
    at('a', 'v1', 5),
    at('a', 'v2', 6),
    at('b', 'v3', 2),
    at('c', 'v4', 3),
    at('d', 'v5', 4),
    { ...sample, club: 'iron' },
    { ...sample, mode: 'uniform-slow' },
  ];

  it('reduces each source within each player before the final quantiles', () => {
    const input = parseLibrary(library(rows));
    const result = cohort(input, 'driver', 'real-time')!;
    expect(result.clips).toBe(7);
    expect(result.sources).toBe(5);
    expect(result.players.map((r) => r.ratio)).toEqual([2, 3, 4, 5]);
    expect(result.middle).toEqual([2.75, 4.25]);
    expect(result.ratio).toBe(3.5);
    expect(result.range![0]).toBeCloseTo(33 / 12);
    expect(result.range![1]).toBeCloseTo(37 / 8);
    expect(cohort(input, 'driver', 'uniform-slow')!.middle).toBeNull();
    expect(cohort(input, 'wedge', 'real-time')).toBeNull();
    expect(input.rows).toHaveLength(9);
  });

  it('is invariant to row order, duplicated views and player names used as object keys', () => {
    const result = cohort(
      parseLibrary(library([...rows, ...rows].reverse())),
      'driver',
      'real-time',
    )!;
    expect(result.ratio).toBe(3.5);
    const input = parseLibrary(library([at('__proto__', 's1', 1), at('constructor', 's1', 3)]));
    const shared = cohort(input, 'driver', 'real-time')!;
    expect(shared.players).toHaveLength(2);
    expect(shared.sources).toBe(1);
    expect(shared.ratio).toBe(2);
  });

  it('distinguishes an estimate from a difference stable across the chosen bounds', () => {
    const group = cohort(parseLibrary(library(rows)), 'driver', 'real-time')!;
    expect(contrast(measure(sample), group)).toMatchObject({
      difference: -0.5,
      direction: 'overlap',
    });
    expect(contrast(measure(at('x', 's', 8)), group).direction).toBe('higher');
    expect(contrast(measure(at('x', 's', 1)), group).direction).toBe('lower');
    const uncertain = cohort(
      parseLibrary(library([...rows, { ...sample, top: 58 }])),
      'driver',
      'real-time',
    )!;
    expect(uncertain.range).toBeNull();
    expect(contrast(measure(sample), uncertain).direction).toBe('unavailable');
  });

  it.each([
    {},
    { ...sample, club: 'any' },
    { ...sample, mode: 'ramped' },
    { ...sample, source: ' ' },
    { ...sample, player: 4 },
    { ...sample, top: '50' },
    { ...sample, step: null },
    { ...sample, player: 'a\nb' },
    { ...sample, uploadUrl: 'file' },
    { ...sample, player: 'a'.repeat(101) },
  ])('rejects an entire mixed file when any record is invalid', (invalid) => {
    expect(() => parseLibrary(library([sample, invalid]))).toThrow(/row 2/i);
  });

  it.each(['', 'null', '[]', '{"schema":"1"}', library([]), library(Array(10001).fill(sample))])(
    'requires a bounded versioned collection',
    (text) => {
      expect(() => parseLibrary(text)).toThrow();
    },
  );
});
