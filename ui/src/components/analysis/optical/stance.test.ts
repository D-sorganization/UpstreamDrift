import { describe, it, expect } from 'vitest';
import { parseTrc, type Vec, type Clip } from './trc';
import { fileText } from './optical.fixture';
import { register, sample, commonWindow, delta, project, commonMarkers } from './stance';

const transform = (v: Vec): Vec => [4 - v[1], 5 + v[0], 3 + v[2]];
function mapped(fn: (p: Vec) => Vec) {
  const c = parseTrc(fileText());
  return {
    ...c,
    frames: c.frames.map((f) => ({ ...f, points: f.points.map((p) => (p ? fn(p) : null)) })),
  };
}
function clip() {
  return parseTrc(fileText());
}

describe('fixed stance registration', () => {
  it('removes translation and yaw without changing subject scale or reflecting the swing', () => {
    const a = register(clip(), 'z', 0);
    const b = register(mapped(transform), 'z', 0);
    expect(b.width).toBeCloseTo(0.5);
    for (let i = 0; i < 3; i++) expect(b.frames[i].points).toEqual(a.frames[i].points);
    expect(b.frames[1].points[2]).toEqual([0, 1, 1]);
    expect(b.frames[0].points[0]).toEqual([-0.25, 0, 0]);
  });
  it('handles Y up by a proper rotation and keeps the original address origin throughout', () => {
    const c = mapped(([x, y, z]) => [x, z, -y]);
    c.frames[2].points[0] = [1, 0, 0];
    const b = register(c, 'y', 0);
    expect(b.frames[2].points[0]).toEqual([1, 0, 0]);
    expect(b.frames[0].points[2]).toEqual([-2, 1, 1]);
    expect(c.frames[0].points[2]).toEqual([-2, 1, -1]);
  });
  it('rejects missing or degenerate ankle pairs and inverted stance landmarks', () => {
    const c = clip();
    expect(() => register(c, 'z', 42)).toThrow(/stance/i);
    c.frames[0].points[0] = null;
    expect(() => register(c, 'z', 0)).toThrow(/ankle/i);
    c.frames[0].points[0] = c.frames[0].points[1];
    expect(() => register(c, 'z', 0)).toThrow(/width/i);
    c.names[2] = 'LToeIn';
    c.frames[0].points[2] = [0, -0.25, 0];
    expect(() => register(c, 'z', 0)).toThrow(/axis|toe/i);
    c.names[1] = 'Right';
    expect(() => register(c, 'z', 0)).toThrow(/RAnkleOut/);
  });
  it('excludes known sentinel, occluded and unassigned markers', () => {
    const c = clip();
    c.names.push('Marker_0:0:0', 'RShoulderTop', 'Uname*36', 'unique');
    const d = clip();
    d.names.push('Marker_0:0:0', 'RShoulderTop', 'Uname*36');
    expect(commonMarkers(c, d)).toEqual(clip().names);
  });
  it('reports signed comparison minus reference in millimetres without coordinate rescaling', () => {
    expect(delta([2, 4, 1], [2.3, 3.6, 1])).toMatchObject({ distance: expect.closeTo(500) });
    expect(delta([2, 4, 1], [2.3, 3.6, 1])?.xyz[1]).toBeCloseTo(-400);
    expect(delta([0, 0, 0], null)).toBeNull();
  });
  it('uses orthographic front, right and overhead projections', () => {
    const p: Vec = [1, 2, 3];
    expect(project(p, 0, 0)).toEqual([-1, 3, 2]);
    expect(project(p, 90, 0)[0]).toBeCloseTo(2);
    expect(project(p, 0, 90)[1]).toBeCloseTo(-2);
    expect(project(p, 0, 90)[2]).toBeCloseTo(3);
  });
});

function clock(hz: number, start: number): Clip {
  return {
    names: ['point'],
    rate: hz,
    frames: Array.from({ length: hz + 1 }, (_, i) => ({
      id: i + 42,
      time: start + i / hz,
      points: [[i / hz, 0, 1]],
    })),
  };
}
describe('event-relative dual clocks', () => {
  const a = clock(360, 3),
    b = clock(240, 0);
  it('keeps only the shared interval and snaps exact anchors without rounding onto a different sample', () => {
    expect(commonWindow(a, 180, b, 60)).toEqual([-0.25, 0.5]);
    expect(sample(a, 180, 0, true)?.frame.id).toBe(222);
    expect(sample(b, 60, 0, true)?.frame.id).toBe(102);
    expect(sample(b, 60, -0.26, true)).toBeNull();
    expect(sample(a, 180, 1, true)).toBeNull();
    expect(commonWindow(a, 0, b, 240)).toBeNull();
  });
  it('uses true elapsed time, identifies interpolated markers, and snaps to the earlier neighbour on ties', () => {
    const x = sample(b, 60, 0.5 / 240, true)!;
    expect(x.frame.points[0]?.[0]).toBeCloseTo(60.5 / 240);
    expect(x.interpolated).toBe(true);
    expect(sample(b, 60, 0.5 / 240, false)?.frame.id).toBe(102);
    expect(sample(b, 60, 1 / 240, true)?.interpolated).toBe(false);
  });
  it('never draws across absent markers, a skipped frame or a long time gap', () => {
    const c = clock(240, 0);
    c.frames[1].points[0] = null;
    expect(sample(c, 0, 0.5 / 240, true)?.frame.points[0]).toBeNull();
    expect(sample(c, 0, 0, true)?.frame.points[0]).toEqual([0, 0, 1]);
    c.frames.splice(1, 1);
    expect(sample(c, 0, 1 / 240, true)).toBeNull();
    expect(sample(c, 0, 1 / 240, false)).toBeNull();
    c.frames[1].id = 43;
    expect(sample(c, 0, 1 / 240, true)).toBeNull();
  });
});
