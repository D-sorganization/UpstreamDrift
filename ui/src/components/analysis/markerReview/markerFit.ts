/** All source coordinates and residuals stay in metres until presentation. */
import type { CandidatePreviewFrame } from '@/api/matchedSwings';

type Joint = CandidatePreviewFrame['joints'][number];
type Target = NonNullable<CandidatePreviewFrame['target_markers']>[number];
type XYZ = [number, number, number];
type Pair = { name: string; model: XYZ; target: XYZ; delta: XYZ; distance: number };
const AXES = { XY: [0, 1], XZ: [0, 2], YZ: [1, 2] } as const;
export type Plane = keyof typeof AXES;

/** Keep invalid coordinates out of the WebGL preview as well as the chart. */
export function validJoint(joint: Joint) {
  return (
    typeof joint?.name === 'string' &&
    !!joint.name.trim() &&
    xyz(joint.position) &&
    Number.isFinite(joint.confidence) &&
    joint.confidence >= 0 &&
    joint.confidence <= 1
  );
}

function unique<T extends { name: string }>(items: T[]) {
  const result = new Map<string, T | null>();
  for (const item of items) {
    if (typeof item?.name !== 'string' || !item.name.trim()) continue;
    result.set(item.name, result.has(item.name) ? null : item);
  }
  return result;
}

function xyz(value: unknown): value is XYZ {
  return (
    Array.isArray(value) &&
    value.length === 3 &&
    value.every((v) => Number.isFinite(v) && Number.isFinite(v * 1000))
  );
}

/** Match names exactly. A masked sample is unknown, even if its stored coordinates are zeros. */
export function markerFit(joints: Joint[], targets: Target[]) {
  const measured = unique(targets);
  const pairs: Pair[] = [];
  for (const [name, joint] of unique(joints)) {
    const entry = measured.get(name);
    if (!joint || entry?.valid !== true || !xyz(entry.position) || !xyz(joint.position)) continue;
    const model = joint.position;
    const target = entry.position;
    const delta: XYZ = [model[0] - target[0], model[1] - target[1], model[2] - target[2]];
    const distance = Math.hypot(...delta);
    if (!Number.isFinite(distance * 1000)) continue;
    pairs.push({ name, model, target, delta, distance });
  }
  pairs.sort((a, b) => b.distance - a.distance || a.name.localeCompare(b.name));
  // Scale by the largest distance to avoid overflow in the sum of squares.
  const peak = pairs[0]?.distance;
  const rms = !pairs.length
    ? null
    : peak === 0
      ? 0
      : peak *
        Math.sqrt(pairs.reduce((total, pair) => total + (pair.distance / peak) ** 2, 0) / pairs.length);
  return { pairs, rms };
}

export const WIDTH = 420;
export const HEIGHT = 284;

/** Equal metres per pixel on both axes. Fit the target and model with the same transform. */
export function project(pairs: Pair[], plane: Plane) {
  if (!pairs.length) throw new RangeError('Select a frame with valid target pairs');
  const [h, v] = AXES[plane];
  let left = Infinity,
    right = -Infinity,
    top = -Infinity,
    bottom = Infinity;
  for (const pair of pairs) {
    for (const p of [pair.model, pair.target]) {
      left = Math.min(left, p[h]);
      right = Math.max(right, p[h]);
      top = Math.max(top, p[v]);
      bottom = Math.min(bottom, p[v]);
    }
  }
  const scale = Math.min(
    (WIDTH - 60) / Math.max(0.001, right - left),
    (HEIGHT - 60) / Math.max(0.001, top - bottom),
  );
  function point(position: XYZ): [number, number] {
    return [
      WIDTH / 2 + (position[h] - (left + right) / 2) * scale,
      HEIGHT / 2 - (position[v] - (bottom + top) / 2) * scale,
    ];
  }
  return { point, scale };
}
