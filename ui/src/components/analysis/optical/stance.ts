import type { Clip, MarkerFrame, Point, Vec } from './trc';

export type Up = 'y' | 'z';
export type Registered = Clip & { width: number };
export interface Sample {
  frame: MarkerFrame;
  interpolated: boolean;
  nextId?: number;
}

/** Known exclusions in motion_matching.loaders._marker_clusters and the tour capture contract. */
export function usable(name: string) {
  return name !== 'Marker_0:0:0' && name !== 'RShoulderTop' && !name.startsWith('Uname*');
}

export function commonMarkers(a: Clip, b: Clip): string[] {
  const names = new Set(b.names);
  return a.names.filter((name) => usable(name) && names.has(name));
}

/** Convert Y-up exports to right-handed Z-up without exchanging the left and right sides. */
function zUp([x, y, z]: Vec, up: Up): Vec {
  return up === 'y' ? [x, -z, y] : [x, y, z];
}

/** Origin is the fixed ankle midpoint at the chosen sample. X runs from left to right. */
export function register(clip: Clip, up: Up, stance: number): Registered {
  const base = clip.frames[stance];
  if (!base) throw new Error('Choose a stance frame in the recording.');
  function ankle(name: string) {
    const point = base.points[clip.names.indexOf(name)];
    if (!point) throw new Error('Missing ankle marker ' + name + ' at this stance frame.');
    return zUp(point, up);
  }
  const a = ankle('LAnkleOut'),
    b = ankle('RAnkleOut');
  const width = Math.hypot(b[0] - a[0], b[1] - a[1]);
  if (width < 0.05 || width > 2) throw new Error('Check the ankle width, units and up axis.');
  const c = (b[0] - a[0]) / width,
    s = (b[1] - a[1]) / width;
  const origin = a.map((v, i) => (v + b[i]) / 2);
  function place(point: Point): Point {
    if (!point) return null;
    const v = zUp(point, up);
    const x = v[0] - origin[0],
      y = v[1] - origin[1];
    return [x * c + y * s + 0, y * c - x * s + 0, v[2] - origin[2] + 0];
  }
  for (const toe of ['LToeIn', 'RToeIn']) {
    const p = place(base.points[clip.names.indexOf(toe)]);
    if (p && p[1] < 0) throw new Error('Toe behind ankle line. Check the up axis and stance frame.');
  }
  const head = place(base.points[clip.names.indexOf('HeadTop')]);
  if (head && head[2] <= 0) throw new Error('Head below the ankle line. Check the up axis.');
  const frames = clip.frames.map((frame) => ({ ...frame, points: frame.points.map(place) }));
  return { ...clip, frames, width };
}

/** Intersect the clocks without stretching either swing or extending the shorter one. */
export function commonWindow(a: Clip, i: number, b: Clip, j: number): [number, number] | null {
  const a0 = a.frames[i].time,
    b0 = b.frames[j].time;
  const lo = Math.max(a.frames[0].time - a0, b.frames[0].time - b0);
  const hi = Math.min(a.frames[a.frames.length - 1].time - a0, b.frames[b.frames.length - 1].time - b0);
  return hi > lo ? [lo, hi] : null;
}

const EPS = 1e-9;

/** Resolve against timestamps, with exact samples preferred over interpolation at either boundary. */
export function sample(clip: Clip, anchor: number, seconds: number, smooth: boolean): Sample | null {
  const { frames, rate } = clip;
  const t = frames[anchor].time + seconds;
  let lo = 0,
    hi = frames.length - 1;
  if (!Number.isFinite(t) || t < frames[0].time - EPS || t > frames[hi].time + EPS) return null;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (frames[mid].time < t) lo = mid + 1;
    else hi = mid;
  }
  const b = frames[lo],
    a = frames[Math.max(0, lo - 1)];
  const nearest = t - a.time <= b.time - t + EPS ? a : b;
  if (Math.abs(t - nearest.time) <= EPS) return { frame: nearest, interpolated: false };
  if (b.id - a.id !== 1 || (b.time - a.time) * rate > 1.5) return null;
  if (!smooth) return { frame: nearest, interpolated: false };
  const u = (t - a.time) / (b.time - a.time);
  const points = a.points.map((v, i): Point => {
    const w = b.points[i];
    if (!v || !w) return null;
    return [v[0] + u * (w[0] - v[0]), v[1] + u * (w[1] - v[1]), v[2] + u * (w[2] - v[2])];
  });
  return { frame: { id: a.id, time: t, points }, nextId: b.id, interpolated: true };
}

export function delta(a: Point, b: Point) {
  if (!a || !b) return null;
  const xyz = a.map((v, i) => (b[i] - v) * 1000);
  return { xyz, distance: Math.hypot(...xyz) };
}

/** Orthographic coordinates and depth. At zero yaw the viewer faces the golfer. */
export function project([x, y, z]: Vec, yaw: number, pitch: number): Vec {
  const h = (yaw * Math.PI) / 180,
    v = (pitch * Math.PI) / 180;
  const d = x * Math.sin(h) + y * Math.cos(h);
  return [
    -x * Math.cos(h) + y * Math.sin(h),
    z * Math.cos(v) - d * Math.sin(v),
    d * Math.cos(v) + z * Math.sin(v),
  ];
}
