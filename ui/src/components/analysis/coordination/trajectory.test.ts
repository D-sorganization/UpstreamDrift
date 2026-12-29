import { describe, it, expect } from 'vitest';
import { example } from './example.fixture';
import { readReplay, makePath, positionOf, sampleAt, mismatch, nextPosition } from './trajectory';

describe('optical turn export', () => {
  it('retains input times, sample identities, markers and gaps', () => {
    const input = example();
    input.pelvis.degrees[2] = null;
    input.club_support[1] = 0;
    const replay = readReplay(input);
    const track = makePath(replay, 'upper_trunk');
    expect(track.rows[0]).toMatchObject({ index: 100, pelvis: 40, upper: 91, separation: 51, time: 1 });
    expect(track.rows[2].separation).toBeNull();
    expect(track.rows[2].upper).toBe(64);
    expect(track.rows[1].club).toBe(0);
    expect(track.count).toBe(4);
    expect(track.duration).toBeCloseTo(0.2);
    expect(makePath(replay, 'shoulder_girdle').rows[1].separation).toBe(67);
  });

  it.each([
    { schema: 'other' },
    { address_s: 1 },
    { times_s: [1, 2, 3, 3, 4] },
    { times_s: [1, 2, 3, 4, NaN] },
    { first_index: -1 },
    { first_index: Number.MAX_SAFE_INTEGER },
    { cadence_s: 0 },
    { club_support: [3] },
    { club_support: [3, 1, 4, 3, 3] },
    { club_support: [0, 3, 3, 3, 3] },
    { times_s: Array(8193).fill(1) },
  ])('rejects bad metadata %#', (patch) => {
    expect(() => readReplay({ ...example(), ...patch })).toThrow();
  });

  it.each([
    { points: null },
    { degrees: [1, 2, 3, 4, '5'] },
    { degrees: [1, 2, 3, 4, Infinity] },
    { points: ['x'] },
    { points: ['x', 'x'] },
    { degrees: [null, null, 0, null, null] },
  ])('rejects malformed or unsupported measurements %#', (patch) => {
    const input = example();
    expect(() => readReplay({ ...input, pelvis: { ...input.pelvis, ...patch } })).toThrow();
  });
  it('rejects comparing a backup pair to a preferred pair only for the affected method', () => {
    const a = readReplay(example()),
      b = example();
    b.shoulder_girdle.points = ['LShoulderTop', 'RShoulderTop'];
    expect(mismatch(a, readReplay(b), 'upper_trunk')).toBeNull();
    expect(mismatch(a, readReplay(b), 'shoulder_girdle')).toMatch(/landmark/i);
    b.pelvis.points = ['WaistLBack', 'WaistRBack'];
    expect(mismatch(a, readReplay(b), 'upper_trunk')).toMatch(/pelvis/i);
  });
});

describe('two clocks', () => {
  const a = makePath(readReplay(example()), 'upper_trunk');
  const b = makePath(readReplay(example(0.4)), 'upper_trunk');
  it('preserves real time and never substitutes the shorter trial’s endpoint', () => {
    expect(sampleAt(a, 0.25, 'elapsed', 0.4)?.index).toBe(102);
    expect(sampleAt(b, 0.25, 'elapsed', 0.4)?.index).toBe(101);
    expect(sampleAt(a, 0.5, 'elapsed', 0.4)?.index).toBe(104);
    expect(sampleAt(a, 0.6, 'elapsed', 0.4)).toBeNull();
  });
  it('aligns by actual elapsed percentage, independent of nonuniform sampling', () => {
    const input = example(0.4);
    input.times_s[2] = 1.18;
    const track = makePath(readReplay(input), 'upper_trunk');
    expect(positionOf(track, 2, 'phase', 0.4)).toBeCloseTo(0.45);
    expect(sampleAt(track, 0.5, 'phase', 0.4)?.index).toBe(102);
    expect(sampleAt(a, 0.5, 'phase', 0.4)?.index).toBe(102);
    expect(positionOf(a, 4, 'phase', 0.4)).toBe(1);
  });
  it('does not carry an observation across a missing span of time', () => {
    const input = example();
    input.times_s = [1, 1.05, 1.3, 1.35, 1.4];
    const path = makePath(readReplay(input), 'upper_trunk');
    expect(path.rows[2].breakBefore).toBe(true);
    expect(sampleAt(path, 0.4, 'phase', 0.4)).toBeNull();
    expect(sampleAt(path, 0.75, 'phase', 0.4)?.index).toBe(102);
  });
  it('steps to a real sample on the chosen clock even when the other swing lasts longer', () => {
    expect(nextPosition(a, 0.25, 'elapsed', 0.4, 1)).toBeCloseTo(0.375);
    expect(nextPosition(a, 0.25, 'elapsed', 0.4, -1)).toBeCloseTo(0.125);
    expect(nextPosition(a, 0.75, 'elapsed', 0.4, -1)).toBeCloseTo(0.5);
    expect(nextPosition(a, 0, 'phase', 0.4, -1)).toBeNull();
    expect(nextPosition(b, 1, 'phase', 0.4, 1)).toBeNull();
  });
});

it.each([Number.MAX_VALUE, -Number.MAX_VALUE])(
  'refuses values that overflow plotting units',
  (value) => {
    const input = example();
    input.pelvis.degrees[1] = value;
    expect(() => readReplay(input)).toThrow();
  },
);
