import type { KinematicsDocument, Point } from "../kinematicsDocument";
import { snapshot, type ReplayOrbit, type SavedView } from "./viewpoint";

export const MIN_DISTANCE = 0.5;
export const MAX_DISTANCE = 10;
const VISIBLE_HEIGHT = 2 / 3; // The replay canvas is 150% of the scene height.
const MARKER_RADIUS = 0.04; // Full confidence in MocapSkeleton3D.

export interface Interval {
  frames: KinematicsDocument["frames"];
  place: (point: Point) => Point;
  marker: number;
  start: number;
  end: number;
}

/** One pass over just the chosen marker. Work in the scene's Y-up coordinate system. */
function bounds({ frames, place, marker, start, end }: Interval) {
  if (
    ![marker, start, end].every(Number.isSafeInteger) ||
    marker < 0 ||
    start < 0 ||
    end < start ||
    end >= frames.length
  )
    throw new RangeError("Choose a valid marker and interval");
  const low: Point = [Infinity, Infinity, Infinity];
  const high: Point = [-Infinity, -Infinity, -Infinity];
  for (let i = start; i <= end; i++) {
    const sample = frames[i][marker];
    if (!sample) throw new RangeError("Marker unavailable in this interval");
    const point = place(sample);
    for (let axis = 0; axis < 3; axis++) {
      if (!Number.isFinite(point[axis])) throw new RangeError("Invalid scene coordinate");
      low[axis] = Math.min(low[axis], point[axis]);
      high[axis] = Math.max(high[axis], point[axis]);
    }
  }
  const half = high.map((v, i) => (v - low[i]) / 2);
  const center = low.map((v, i) => v + half[i]) as Point;
  const radius = Math.hypot(...half) + MARKER_RADIUS;
  if (!Number.isFinite(radius)) throw new RangeError("Invalid marker extent");
  return { center, radius };
}

/** Fit a sphere at every orbit angle, with ten percent room inside the tighter edge. */
function fitDistance({ object }: ReplayOrbit, radius: number, zoom: number) {
  const { aspect, fov } = object;
  if (!aspect || !fov || !Number.isFinite(aspect) || aspect <= 0 || fov <= 0 || fov >= 180)
    throw new RangeError("Expected a perspective camera");
  const tangent = (Math.tan((fov * Math.PI) / 360) * Math.min(aspect, VISIBLE_HEIGHT) * 0.9) / zoom;
  const distance = radius / Math.sin(Math.atan(tangent));
  if (distance > MAX_DISTANCE) throw new RangeError("Widen the scene or shorten the interval");
  return Math.max(distance, MIN_DISTANCE);
}

/** Return a fixed viewpoint. The camera never follows playback automatically. */
export function frameMarker(
  orbit: ReplayOrbit,
  interval: Interval,
  mode: "center" | "range",
): SavedView {
  const { zoom } = snapshot(orbit);
  const { center, radius } = bounds(interval);
  const offset = orbit.object.position.clone().sub(orbit.target);
  const distance = offset.length();
  if (!Number.isFinite(distance) || distance === 0)
    throw new RangeError("Unknown camera direction");
  if (mode === "range") offset.setLength(fitDistance(orbit, radius, zoom));
  const position = offset.add(orbit.target.clone().fromArray(center)).toArray();
  return { target: center, position, zoom };
}
