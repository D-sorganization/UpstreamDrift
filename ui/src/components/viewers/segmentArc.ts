import type { KinematicsDocument, Point } from "./kinematicsDocument";
import { scenePoints } from "./playback";

function offset(point: Point, origin: Point): Point {
  return [point[0] - origin[0], point[1] - origin[1], point[2] - origin[2]];
}

/** Spherical interpolation of actual directions. Unlike quaternion signs,
 * reversing a link changes the pose. Antipodes have no unique arc. */
function blend(a: Point, b: Point, t: number): Point | null {
  const start = Math.hypot(...a);
  const end = Math.hypot(...b);
  if (Math.min(start, end) < 1e-10 || !Number.isFinite(Math.max(start, end))) return null;
  const u = a.map((n) => n / start);
  const v = b.map((n) => n / end);
  const dot = u.reduce((sum, n, i) => sum + n * v[i], 0);
  if (dot <= -0.999999) return null;
  const angle = Math.acos(Math.min(1, dot));
  const left = angle < 1e-7 ? 1 - t : Math.sin((1 - t) * angle);
  const right = angle < 1e-7 ? t : Math.sin(t * angle);
  const direction = u.map((n, i) => left * n + right * v[i]);
  const length = (1 - t) * start + t * end;
  const scale = length / Math.hypot(...direction);
  return direction.map((n) => n * scale) as Point;
}

/** Resolve the validated forest once. The source may list children first. */
function linkOrder(joints: KinematicsDocument["joints"]) {
  const children = new Map<string, number[]>();
  const roots: number[] = [];
  joints.forEach(({ parent }, i) => {
    if (parent === null) roots.push(i);
    else {
      if (!children.has(parent)) children.set(parent, []);
      children.get(parent)!.push(i);
    }
  });
  const links: [number, number][] = [];
  for (let cursor = 0; cursor < roots.length; cursor++) {
    const parent = roots[cursor];
    for (const child of children.get(joints[parent].name) ?? []) {
      links.push([parent, child]);
      roots.push(child);
    }
  }
  if (roots.length !== joints.length) throw new RangeError("Expected a validated joint tree");
  return links;
}

/** Pure display sampler. Integer positions return the exact recorded array. */
export function prepareArcs({ joints, frames }: KinematicsDocument) {
  const links = linkOrder(joints);
  return (position: number) => {
    const points = scenePoints(frames, position);
    const index = Math.floor(position);
    const t = position - index;
    let fallback = 0;
    if (!t) return { points, fallback };
    const a = frames[index];
    const b = frames[index + 1];
    for (const [parent, child] of links) {
      const left = offset(a[child], a[parent]);
      const right = offset(b[child], b[parent]);
      const arc = blend(left, right, t);
      const relative = arc ?? left.map((n, axis) => n * (1 - t) + right[axis] * t);
      const point = points[parent].map((n, axis) => n + relative[axis]) as Point;
      if (point.every(Number.isFinite)) points[child] = point;
      else {
        fallback++;
        continue;
      }
      if (!arc) fallback++;
    }
    return { points, fallback };
  };
}
