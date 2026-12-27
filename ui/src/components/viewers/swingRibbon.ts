/**
 * Two-marker swing ribbon for the 3D kinematics orbit scene (#17749).
 *
 * Pure geometry over recorded frames: the two paths are the recorded marker
 * endpoints; the triangles between consecutive samples are an illustrative
 * connecting surface, never measurement. The window is the trailing history
 * ending at the current recorded frame, bounded below by the loop start, so
 * reverse scrubbing shrinks it deterministically. Coordinates stay in the
 * clip's own frame; callers map them through the same scene fit as the
 * skeleton (`fitToScene`), sharing its floor and scale.
 */

import type { Point } from "./kinematicsDocument";

/** Hard cap on ribbon samples, whatever window or clip size is requested. */
export const MAX_RIBBON_SAMPLES = 240;

export interface SwingRibbonRequest {
  frames: Point[][];
  joints: { name: string }[];
  markerA: string;
  markerB: string;
  /** Inclusive loop bounds and current recorded frame (0-based). */
  start: number;
  end: number;
  frame: number;
  /** Trailing history length in recorded frames, >= 1. */
  windowFrames: number;
  maxSamples?: number;
}

export interface SwingRibbonSample {
  frame: number;
  a: Point;
  b: Point;
}

export interface SwingRibbon {
  markerA: string;
  markerB: string;
  firstFrame: number;
  lastFrame: number;
  /** Effective span in recorded frames, before decimation to maxSamples. */
  frameCount: number;
  samples: SwingRibbonSample[];
  /** Flat illustrative triangles (3 vertices each) between samples. */
  triangles: Point[];
}

function fail(message: string): never {
  throw new RangeError(message);
}

function intAt(value: unknown, name: string): number {
  // typeof rejects booleans and strings; isSafeInteger rejects NaN/infinity.
  if (typeof value !== "number" || !Number.isSafeInteger(value))
    fail(`${name} must be a safe integer`);
  return value;
}

function markerIndex(joints: { name: string }[], name: unknown, label: string): number {
  if (typeof name !== "string" || name.trim() === "")
    fail(`${label} must be a non-blank marker name`);
  const index = joints.findIndex((joint) => joint.name === name);
  if (index < 0) fail(`${label} "${name}" is not a joint in this clip`);
  return index;
}

function recordedPoint(frames: Point[][], frame: number, joint: number): Point {
  const point = frames[frame]?.[joint];
  const valid =
    Array.isArray(point) && point.length === 3 && point.every(Number.isFinite);
  if (!valid) fail(`frames[${frame}][${joint}] must be three finite numbers`);
  return [...point] as Point;
}

/** Build the bounded two-marker ribbon for the current recorded frame. */
export function buildSwingRibbon(request: SwingRibbonRequest): SwingRibbon {
  const { frames, joints } = request;
  if (!Array.isArray(frames) || frames.length === 0) fail("frames must be a non-empty clip");
  if (!Array.isArray(joints) || joints.length < 2) fail("joints must list at least two markers");
  const aIndex = markerIndex(joints, request.markerA, "markerA");
  const bIndex = markerIndex(joints, request.markerB, "markerB");
  if (aIndex === bIndex) fail("markerA and markerB must be different markers");

  const start = intAt(request.start, "start");
  const end = intAt(request.end, "end");
  const frame = intAt(request.frame, "frame");
  const windowFrames = intAt(request.windowFrames, "windowFrames");
  const maxSamples = intAt(request.maxSamples ?? MAX_RIBBON_SAMPLES, "maxSamples");
  if (start < 0 || end >= frames.length || start > end)
    fail("start/end must be an inclusive interval inside the clip");
  if (frame < start || frame > end) fail("frame must lie inside the loop interval");
  if (windowFrames < 1) fail("windowFrames must be at least 1");
  if (maxSamples < 1 || maxSamples > MAX_RIBBON_SAMPLES)
    fail(`maxSamples must be between 1 and ${MAX_RIBBON_SAMPLES}`);

  const firstFrame = Math.max(start, frame - windowFrames + 1);
  const frameCount = frame - firstFrame + 1;
  // Evenly decimate to at most maxSamples, always keeping the current frame.
  const indices: number[] = [];
  for (let i = 0; i < maxSamples; i++) {
    const index = maxSamples === 1
      ? frame
      : firstFrame + Math.round((i * (frameCount - 1)) / (maxSamples - 1));
    if (indices[indices.length - 1] !== index) indices.push(index);
    if (index >= frame) break;
  }

  const samples = indices.map((index) => ({
    frame: index,
    a: recordedPoint(frames, index, aIndex),
    b: recordedPoint(frames, index, bIndex),
  }));
  const triangles: Point[] = [];
  for (let i = 1; i < samples.length; i++) {
    const prev = samples[i - 1];
    const next = samples[i];
    triangles.push(prev.a, prev.b, next.b, prev.a, next.b, next.a);
  }
  return {
    markerA: request.markerA,
    markerB: request.markerB,
    firstFrame,
    lastFrame: frame,
    frameCount,
    samples,
    triangles,
  };
}
