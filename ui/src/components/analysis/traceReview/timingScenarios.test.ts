import { describe, expect, it } from 'vitest';
import { prepare, scenarios } from './timingScenarios';
import { align, parseClip, sample, type Point } from './traceSamples';

function line(ms: number[], values: (number | null)[]): Point[] {
  return ms.map((t, i) => ({ ms: t, value: values[i] }));
}
const a = line([-20, -10, 0, 10, 20], [1, 2, 4, 6, 8]);
const b = line([-14, -6, 0, 4, 11], [8, 6, 5, 4, 1]);
const grid = (time = 0, n = 1) => scenarios([prepare(a), prepare(b)], time, n);

describe('two independent event shifts', () => {
  it('reports the full signed range and the nominal B minus A difference', () => {
    const g = grid();
    expect(g.cells.map((row) => row.map((v) => v.delta))).toEqual([
      [4, 3, 2],
      [2, 1, 0],
      [0, -1, -2],
    ]);
    expect(g.min).toBe(-2);
    expect(g.max).toBe(4);
    expect(g.count).toBe(9);
    expect(g.nominal).toBe(1);
    expect(g.direction).toBe('Both signs');
  });
  it('moves the anchor by index before seeking in physical time, earlier on ties', () => {
    const g = grid(5);
    const v = g.cells[0][2];
    expect(v.a).toMatchObject({
      shift: -1,
      anchorIndex: 1,
      anchorMs: -10,
      index: 1,
      actualMs: 0,
      value: 2,
    });
    expect(v.b).toMatchObject({
      shift: 1,
      anchorIndex: 3,
      anchorMs: 4,
      index: 4,
      actualMs: 7,
      value: 1,
    });
    expect(v.delta).toBe(-1);
  });
  it('omits unavailable anchors, samples and unsupported times without clipping', () => {
    const g = grid(11, 3);
    expect(g.cells.length).toBe(7);
    expect(g.cells[0][3].a.reason).toBe('No anchor');
    expect(g.cells[3][4].b.reason).toBe('Outside recording');
    expect(g.count).toBe(9);
    const missing = line([-10, 0, 10], [null, null, null]);
    const h = scenarios([prepare(a), prepare(missing)], 0, 1);
    expect(h.nominal).toBeNull();
    expect(h.min).toBeNull();
    expect(h.count).toBe(0);
    expect(h.direction).toBe('No paired observations');
    expect(h.cells[1][1].b.reason).toBe('Missing value');
  });
  it('leaves long clock gaps blank while retaining their endpoints', () => {
    const c = prepare(line([-15, -10, -5, 0, 80, 85], [1, 2, 3, 4, 5, 6]));
    expect(scenarios([c, c], 20, 1).cells[1][1].a.reason).toBe('Clock gap');
    expect(scenarios([c, c], 80, 1).nominal).toBe(0);
  });
  it('absorbs roundoff at a shifted last observation, never extends a real interval', () => {
    const c = prepare(line([-10, 0, 10 - 1e-11], [0, 1, 2]));
    expect(scenarios([c, c], 10, 1).nominal).toBe(0);
    expect(scenarios([c, c], 10.001, 1).nominal).toBeNull();
  });
  it('keeps a zero distinct from a strictly signed range', () => {
    const c = prepare(line([-1, 0, 1], [1, 1, 1]));
    const d = prepare(line([-1, 0, 1], [1, 3, 5]));
    const e = prepare(line([-1, 0, 1], [3, 3, 3]));
    expect(scenarios([c, c], 0, 1).direction).toBe('All zero');
    expect(scenarios([c, d], 0, 1).direction).toBe('Zero or positive');
    expect(scenarios([d, c], 0, 1).direction).toBe('Zero or negative');
    expect(scenarios([c, e], 0, 1).direction).toBe('All positive');
    expect(scenarios([e, c], 0, 1).direction).toBe('All negative');
  });
  it('excludes nonfinite differences', () => {
    const c = prepare(line([0, 1], [Number.MAX_VALUE, 1]));
    const d = prepare(line([0, 1], [-Number.MAX_VALUE, 1]));
    expect(scenarios([c, d], 0, 1).nominal).toBeNull();
  });
  it('checks aligned clocks and bounds the number of cells', () => {
    for (const ts of [[], [0], [0, 0], [1, 2], [0, Infinity], [0, -1]])
      expect(() => prepare(line(ts, ts))).toThrow();
    for (const r of [0, -1, 4, 0.5, NaN]) expect(() => grid(0, r)).toThrow();
    expect(() => grid(NaN)).toThrow();
  });
});

/** The same swing speed recorded at a chosen rate, with contact 0.6 s in. */
function recording(fps: number, origin: number, gain: number) {
  const times = Array.from({ length: 1.4 * fps + 1 }, (_, i) => origin + i / fps);
  return parseClip({
    times,
    events: { impact: 0.6 * fps },
    provenance: { source: 'fps', calibration_id: 'A', world_frame: 'Z up', convention: 'SI' },
    channels: {
      speed: {
        unit: 'm/s',
        frame: 'world',
        definition: 'Speed',
        values: times.map((t) => gain * Math.sin(40 * (t - origin))),
      },
    },
  });
}

it.each([
  [240, 120],
  [120, 240],
  [240, 240],
  [360, 240],
])('reads the same samples as the cursor headline at %s and %s fps', (fpsA, fpsB) => {
  const lines = align(recording(fpsA, 7, 1), recording(fpsB, 31, 1.001), 'impact', 'speed');
  const clocks = [prepare(lines[0]), prepare(lines[1])] as const;
  const stops = lines[0].slice(1, -1).map((p) => p.ms);
  const disagree = stops.filter((ms) => {
    const [a, b] = lines.map((line) => sample(line, ms)!.value!);
    return scenarios(clocks, ms, 1).nominal !== b - a;
  });
  expect(stops.length).toBeGreaterThan(160);
  expect(disagree).toEqual([]);
});
