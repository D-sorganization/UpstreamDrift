import type { SkeletonJointData as Joint } from '@/utils/skeletonJoints';
import body from './body.json';

export type Plane = 'xy' | 'xz' | 'zy';
type Vector = [number, number, number];
export type Focus = { center: Vector; radius: number };
export type Edge = { child: string; start: Vector; end: Vector; confidence: number; color: string };

const labels = new Set(body.flatMap(([a, b]) => [a, b]));
export const hues = { left: '#56d6c1', right: '#ffb568', middle: '#b6c9ec', source: '#60a5fa' };
function tint(region: string) {
  if (region.startsWith('left_')) return hues.left;
  if (region.startsWith('right_')) return hues.right;
  return region ? hues.middle : hues.source;
}
const bodyColors = new Map<string, string>();
for (const [a, b, region] of body) {
  for (const name of [a, b]) {
    if (!bodyColors.has(name)) bodyColors.set(name, tint(region));
  }
}
function orient([x, y, z = 0]: number[], plane: Plane): Vector {
  if (plane === 'xz') return [x, z, -y];
  if (plane === 'zy') return [z, y, -x];
  return [x, y, z];
}

/** Display only measured endpoints. Never bridge a missing marker. */
export function scene(joints: Joint[], plane: Plane, minimum: number, bodyOnly: boolean) {
  if (!Number.isFinite(minimum) || minimum < 0 || minimum > 1)
    throw new RangeError('Expected confidence in [0,1]');
  const names = new Set(joints.map((j) => j.name));
  const available = names.size === joints.length && [...labels].every((name) => names.has(name));
  const linked = bodyOnly && available;
  const points = joints
    .filter(
      ({ name, confidence, position: p }) =>
        (!linked || labels.has(name)) &&
        confidence > 0 &&
        confidence >= minimum &&
        confidence <= 1 &&
        p.length >= 2 &&
        p.slice(0, 3).every(Number.isFinite),
    )
    .map((j) => ({
      ...j,
      position: orient(j.position, plane),
      color: linked ? bodyColors.get(j.name) : hues.source,
    }));
  const byName = new Map(points.map((p) => [p.name, p]));
  const edges: Edge[] = [];
  const pairs = linked ? body : points.flatMap((j) => (j.parent ? [[j.parent, j.name, '']] : []));
  for (const [a, b, region] of pairs) {
    const from = byName.get(a),
      to = byName.get(b);
    if (from && to)
      edges.push({
        child: b,
        start: from.position,
        end: to.position,
        confidence: Math.min(from.confidence, to.confidence),
        color: tint(region),
      });
  }
  return { points, edges, available, linked };
}

/** Fixed source-space centre and enclosing sphere, valid under orbit. */
export function focus(points: Joint[]): Focus | null {
  if (!points.length) return null;
  const low = [Infinity, Infinity, Infinity],
    high = low.map((v) => -v);
  for (const { position: p } of points) {
    for (let i = 0; i < 3; i++) {
      low[i] = Math.min(low[i], p[i]);
      high[i] = Math.max(high[i], p[i]);
    }
  }
  const mid = (i: number) => (low[i] + high[i]) / 2;
  const center: Vector = [mid(0), mid(1), mid(2)];
  const radius = points.reduce(
    (r, { position: [x, y, z] }) =>
      Math.max(r, Math.hypot(x - center[0], y - center[1], z - center[2])),
    0,
  );
  return { center, radius: radius || 1 };
}

export function project([x, y]: number[], fit: Focus | null): [number, number] {
  if (!fit) return [x, y];
  const scale = 0.86 / fit.radius;
  return [(x - fit.center[0]) * scale, (y - fit.center[1]) * scale];
}
