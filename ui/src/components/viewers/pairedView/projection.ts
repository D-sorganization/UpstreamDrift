import type { KinematicsDocument, Point } from '../kinematicsDocument';

type Project = (point: Point) => Point;

/** Downrange, right as seen looking downrange, up. Positive yaw about +up. */
export function alignment(up: KinematicsDocument['up_axis'], degrees: number): Project {
  if ((up !== 'y' && up !== 'z') || !Number.isFinite(degrees) || Math.abs(degrees) > 180) {
    throw new RangeError('Expected Y or Z up and an angle between −180° and +180°');
  }
  const radians = degrees * Math.PI / 180;
  const cos = Math.cos(radians);
  const sin = Math.sin(radians);
  return ([x, y, z]) => {
    const left = up === 'z' ? y : -z;
    return [x * cos + left * sin, x * sin - left * cos, up === 'z' ? z : y];
  };
}

/** One square-pixel scale and common vertical origin for the entire recording. */
export function clipFit(frames: Point[][], orient: Project) {
  const low = [Infinity, Infinity, Infinity];
  const high = [-Infinity, -Infinity, -Infinity];
  for (const frame of frames) {
    for (const point of frame) {
      const p = orient(point);
      for (let axis = 0; axis < 3; axis++) {
        low[axis] = Math.min(low[axis], p[axis]);
        high[axis] = Math.max(high[axis], p[axis]);
      }
    }
  }
  const spans = high.map((value, i) => value - low[i]);
  if (!spans.every(Number.isFinite)) return null;
  const scale = 1 / Math.max(spans[0] / 352, spans[1] / 352, spans[2] / 272, 1 / 10000);
  if (!(scale > 0 && Number.isFinite(scale))) return null;
  const middle = low.map((a, i) => a + spans[i] / 2);
  const screen: Project = (point) => {
    const [along, right, up] = orient(point);
    return [
      200 + (along - middle[0]) * scale,
      200 + (right - middle[1]) * scale,
      160 - (up - middle[2]) * scale,
    ];
  };
  const base = 10 ** Math.floor(Math.log10(82 / scale));
  const tick = base * ([5, 2, 1].find((n) => n * base * scale <= 82) ?? 1);
  return { screen, scale, tick };
}
