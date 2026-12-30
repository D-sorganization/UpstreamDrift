import type { KinematicsDocument } from "../kinematicsDocument";

/** Consecutive measured chords. Entry i ends at frame start + i + 1. */
export function profile(data: KinematicsDocument, joint: number, start: number, end: number) {
  const { frames, frame_rate_hz: rate } = data;
  if (![joint, start, end].every(Number.isInteger) || joint < 0 || joint >= data.joints.length ||
      start < 0 || start >= end || end >= frames.length || !Number.isFinite(rate) || rate <= 0)
    throw new RangeError("Choose a marker and at least two consecutive samples");
  const speeds: number[] = [];
  let total = 0;
  let peak = -1;
  let firstPeak = start;
  let ties = 0;
  for (let frame = start + 1; frame <= end; frame++) {
    const a = frames[frame - 1][joint];
    const b = frames[frame][joint];
    const distance = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const speed = distance * rate;
    total += distance;
    if (!Number.isFinite(speed) || !Number.isFinite(total))
      throw new RangeError("Marker range is too large to measure");
    speeds.push(speed);
    if (speed > peak) {
      firstPeak = frame;
      peak = speed;
      ties = 1;
    } else if (speed === peak) ties++;
  }
  const mean = total / speeds.length * rate;
  if (!Number.isFinite(mean)) throw new RangeError("Mean speed unavailable");
  return { speeds, total, mean, peak, firstPeak, ties };
}

/** Keep the earliest fastest actual chord per display bin. End is exclusive. */
export function speedBins(speeds: number[]) {
  const width = Math.ceil(speeds.length / 360);
  const bins = [];
  for (let start = 0; start < speeds.length; start += width) {
    const end = Math.min(start + width, speeds.length);
    let index = start;
    for (let i = start + 1; i < end; i++)
      if (speeds[i] > speeds[index]) index = i;
    bins.push({ start, end, index, speed: speeds[index] });
  }
  return bins;
}
