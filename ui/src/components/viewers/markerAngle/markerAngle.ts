import type { Point } from "../kinematicsDocument";

export type Triplet = [number, number, number];

// Scale each ray independently before taking products. The common scale cancels
// in atan2, even for nearly parallel rays where acos would round to zero.
function ray(point: Point, origin: Point) {
  const d = point.map((v, i) => v - origin[i]);
  const scale = Math.max(...d.map(Math.abs));
  return scale && Number.isFinite(scale) ? d.map(v => v / scale) : null;
}

/** One unsigned interior angle (degrees) per validated frame, null for an undefined ray. */
export function angleTrace(frames: Point[][], indices: Triplet): (number | null)[] {
  if (!frames.length || indices.length !== 3 || new Set(indices).size !== 3 ||
      indices.some(i => !Number.isSafeInteger(i) || i < 0 || i >= frames[0].length))
    throw new RangeError("Choose three distinct markers in a nonempty clip");
  const [first, vertex, second] = indices;
  return frames.map(frame => {
    const a = ray(frame[first], frame[vertex]);
    const b = ray(frame[second], frame[vertex]);
    if (!a || !b) return null;
    const [x, y, z] = a;
    const [u, v, w] = b;
    const sine = Math.hypot(y*w - z*v, z*u - x*w, x*v - y*u);
    return Math.atan2(sine, x*u + y*v + z*w) * 180 / Math.PI;
  });
}

/** Format a measured value for the dial and range labels. */
export const degrees = (value: number) => value.toFixed(1) + "°";
