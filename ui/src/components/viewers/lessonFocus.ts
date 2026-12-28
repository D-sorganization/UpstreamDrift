/** Transient lesson-focus preferences shared by both 3D viewer panels (#17754). */

import type { Point } from "./kinematicsDocument";

export type FocusEndpoint = "start" | "end";
export type ExtraLink = readonly [string, string];

export interface LessonFocusState {
  readonly markers: readonly string[];
  readonly startMarker: string;
  readonly endMarker: string;
  readonly active: FocusEndpoint;
  readonly showGrid: boolean;
  readonly extraLinks: readonly ExtraLink[];
}

export const MAX_RIBBON_SAMPLES = 512;

function requireMarkers(markers: readonly string[], minimum = 2): readonly string[] {
  if (!Array.isArray(markers) || markers.some((name) => typeof name !== "string"))
    throw new TypeError("Markers must be an array of strings");
  const names = [...markers]; // Raw, as parseKinematicsDocument keeps them: trim only to find blanks.
  if (names.length < minimum || names.some((name) => !name.trim()) || new Set(names).size !== names.length)
    throw new RangeError("At least two distinct, non-blank markers are required");
  return names;
}

function requireState(state: LessonFocusState): LessonFocusState {
  if (typeof state !== "object" || state === null) throw new TypeError("Lesson focus state is required");
  requireMarkers(state.markers, 1); // One-marker clips have no endpoint pair to edit.
  if (typeof state.showGrid !== "boolean") throw new TypeError("showGrid must be a boolean");
  if (state.active !== "start" && state.active !== "end")
    throw new TypeError('active must be "start" or "end"');
  return state;
}

function requireMarker(state: LessonFocusState, name: string): string {
  if (typeof name !== "string") throw new TypeError("Marker name must be a string");
  if (!state.markers.includes(name)) throw new RangeError(`Unknown marker: ${name}`);
  return name;
}

/** Fresh preferences for a recording: first two markers, grid on, no links. */
export function createLessonFocus(markers: readonly string[]): LessonFocusState {
  const names = requireMarkers(markers);
  return {
    markers: names,
    startMarker: names[0],
    endMarker: names[1],
    active: "start",
    showGrid: true,
    extraLinks: [],
  };
}

export function switchAttention(state: LessonFocusState): LessonFocusState {
  requireState(state);
  return { ...state, active: state.active === "start" ? "end" : "start" };
}

/** Point an endpoint at `name`; reusing the other's marker swaps the two. */
export function setFocusMarker(
  state: LessonFocusState,
  endpoint: FocusEndpoint,
  name: string,
): LessonFocusState {
  requireState(state);
  if (endpoint !== "start" && endpoint !== "end")
    throw new TypeError('Endpoint must be "start" or "end"');
  requireMarker(state, name);
  const other = endpoint === "start" ? "end" : "start";
  const otherKey = other === "start" ? "startMarker" : "endMarker";
  const key = endpoint === "start" ? "startMarker" : "endMarker";
  if (state[otherKey] === name) return { ...state, [key]: name, [otherKey]: state[key] };
  return { ...state, [key]: name };
}

export function toggleGrid(state: LessonFocusState): LessonFocusState {
  requireState(state);
  return { ...state, showGrid: !state.showGrid };
}

const linkKey = (a: string, b: string): ExtraLink => (a < b ? [a, b] : [b, a]);

/** Add or remove an editable direct link between two distinct markers. */
export function toggleExtraLink(
  state: LessonFocusState,
  a: string,
  b: string,
): LessonFocusState {
  requireState(state);
  requireMarker(state, a);
  requireMarker(state, b);
  if (a === b) throw new RangeError("A link needs two distinct markers");
  const link = linkKey(a, b);
  const exists = state.extraLinks.some(([x, y]) => x === link[0] && y === link[1]);
  return {
    ...state,
    extraLinks: exists
      ? state.extraLinks.filter(([x, y]) => !(x === link[0] && y === link[1]))
      : [...state.extraLinks, link],
  };
}

/** Parent, children and editable-link partners of the active marker. */
export function focusNeighborNames(
  state: LessonFocusState,
  joints: readonly { name: string; parent: string | null }[],
): string[] {
  requireState(state);
  const activeName = state.active === "start" ? state.startMarker : state.endMarker;
  const neighbors = new Set<string>();
  for (const joint of joints) {
    if (joint.name === activeName && joint.parent && joint.parent !== activeName)
      neighbors.add(joint.parent);
    if (joint.parent === activeName && joint.name !== activeName) neighbors.add(joint.name);
  }
  for (const [x, y] of state.extraLinks) {
    if (x === activeName) neighbors.add(y);
    if (y === activeName) neighbors.add(x);
  }
  neighbors.delete(activeName);
  return [...neighbors].sort();
}

function requireIndex(value: number, label: string): number {
  if (typeof value !== "number") throw new TypeError(`${label} must be a number`);
  if (!Number.isSafeInteger(value)) throw new RangeError(`${label} must be an integer`);
  return value;
}

/** Recorded (never interpolated) consecutive positions, capped at `cap`. */
export function ribbonHistory(
  frames: readonly (readonly (readonly number[])[])[],
  markerIndex: number,
  currentFrame: number,
  loopStart: number,
  cap: number = MAX_RIBBON_SAMPLES,
): Point[] {
  if (!Array.isArray(frames) || frames.length === 0)
    throw new RangeError("At least one recorded frame is required");
  requireIndex(markerIndex, "Marker index");
  requireIndex(currentFrame, "Current frame");
  requireIndex(loopStart, "Loop start");
  requireIndex(cap, "Cap");
  if (cap < 1) throw new RangeError("Cap must be at least 1");
  if (markerIndex < 0 || markerIndex >= frames[0].length)
    throw new RangeError("Marker index is outside the clip");
  if (loopStart < 0 || currentFrame < loopStart || currentFrame >= frames.length)
    throw new RangeError("Current frame must lie inside the recorded loop interval");
  const from = Math.max(loopStart, currentFrame - cap + 1);
  const history: Point[] = [];
  for (let frame = from; frame <= currentFrame; frame += 1) {
    const point = frames[frame][markerIndex];
    if (
      !Array.isArray(point) ||
      point.length !== 3 ||
      point.some((value) => typeof value !== "number" || !Number.isFinite(value))
    )
      throw new RangeError(`Recorded marker position at frame ${frame} is not finite`);
    history.push([...point] as Point);
  }
  return history;
}
