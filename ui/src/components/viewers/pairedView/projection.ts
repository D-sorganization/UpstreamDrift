import type { KinematicsDocument, Point } from "../kinematicsDocument";

type Project = (point: Point) => Point;

/** Return [along target, target cross up, height] in metres. */
export function orientation(up: KinematicsDocument["up_axis"], degrees: number): Project {
  if (!Number.isFinite(degrees) || Math.abs(degrees) > 180) {
    throw new RangeError("Target direction must be within ±180 degrees");
  }
  const radians = degrees * Math.PI / 180;
  const c = Math.cos(radians);
  const s = Math.sin(radians);
  return ([x, y, z]: Point): Point => {
    const side = up === "y" ? z : -y;
    return [c * x - s * side, s * x + c * side, up === "y" ? y : z];
  };
}

/**
 * Fit both 400 × 320 panels together. Never refit on frame changes.
 *
 * Right × up points at the viewer. Along target × up is a right-hander's toe
 * side, so Face-On sees the front. A left-hander faces the other way and the
 * same view needs the target on the left. Down the Line suits both.
 */
export function fitPair(frames: Point[][], project: Project, leftHanded = false) {
  const low = [Infinity, Infinity, Infinity];
  const high = [-Infinity, -Infinity, -Infinity];
  for (const frame of frames) {
    for (const point of frame) {
      const projected = project(point);
      for (let i = 0; i < 3; i++) {
        low[i] = Math.min(low[i], projected[i]);
        high[i] = Math.max(high[i], projected[i]);
      }
    }
  }
  const span = high.map((value, i) => value - low[i]);
  if (!span.every(Number.isFinite)) throw new RangeError("Expected finite clip bounds");
  const mid = low.map((value, i) => value + span[i] / 2);
  const scale = Math.min(344 / Math.max(span[0], span[1], 0.01), 264 / Math.max(span[2], 0.01));
  const locate = (point: Point): Point => {
    const [x, side, height] = project(point);
    return [
      200 + (leftHanded ? mid[0] - x : x - mid[0]) * scale,
      200 + (side - mid[1]) * scale,
      160 - (height - mid[2]) * scale,
    ];
  };
  return { scale, locate };
}
