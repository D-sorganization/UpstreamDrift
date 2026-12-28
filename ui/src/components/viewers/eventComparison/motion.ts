import type { KinematicsDocument } from "../kinematicsDocument";

export type Metric = "height" | "horizontal";

function checkIndex(index: number, size: number) {
  if (!Number.isSafeInteger(index) || index < 0 || index >= size)
    throw new RangeError("Select a recorded sample or landmark");
}

/** Document sample time, relative to a coach-selected event. */
export function elapsed(index: number, anchor: number, rate: number) {
  const ms = (index - anchor) * 1000 / rate;
  if (!(Number.isFinite(rate) && rate > 0 && Number.isFinite(ms)))
    throw new RangeError("Unsupported sample rate");
  return ms;
}

/** No clamping to an endpoint outside measured support. Ties go earlier. */
export function nearest(data: KinematicsDocument, anchor: number, ms: number) {
  checkIndex(anchor, data.frames.length);
  if (!Number.isFinite(ms)) throw new RangeError("Expected a finite time");
  const rate = data.frame_rate_hz;
  const last = data.frames.length - 1;
  const relative = ms * (rate / 1000);
  const tolerance = 8 * Number.EPSILON * Math.max(1, Math.abs(relative), anchor);
  if (relative < -anchor - tolerance || relative > last - anchor + tolerance) return null;
  const index = Math.ceil(anchor + relative - 0.5 - tolerance);
  return { index: index || 0, offset: elapsed(index, anchor, rate) - ms };
}

/** Signed height change or magnitude of horizontal displacement in metres. */
export function series(data: KinematicsDocument, joint: number, anchor: number, metric: Metric) {
  checkIndex(joint, data.joints.length);
  checkIndex(anchor, data.frames.length);
  const origin = data.frames[anchor][joint];
  const up = data.up_axis === "y" ? 1 : 2;
  const side = 3 - up;
  return data.frames.map((frame) => {
    const point = frame[joint];
    const value = metric === "height"
      ? point[up] - origin[up]
      : Math.hypot(point[0] - origin[0], point[side] - origin[side]);
    if (!Number.isFinite(value)) throw new RangeError("Unsupported landmark range");
    return value;
  });
}

/** Bound SVG complexity. Readouts still use every recorded sample. */
export function traceIndices(values: number[]) {
  const width = Math.ceil(values.length / 600);
  if (!width) return [];
  const indices = new Set([0]);
  for (let start = 0; start < values.length; start += width) {
    let low = start;
    let high = start;
    const limit = Math.min(start + width, values.length);
    for (let i = start + 1; i < limit; i++) {
      if (values[i] < values[low]) low = i;
      if (values[i] > values[high]) high = i;
    }
    indices.add(Math.min(low, high));
    indices.add(Math.max(low, high));
  }
  indices.add(values.length - 1);
  return [...indices];
}
