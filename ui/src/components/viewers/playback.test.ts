import { expect, it } from "vitest";
import { framePosition, replayPosition, scenePoints } from "./playback";
import type { Point } from "./kinematicsDocument";

const loop = { start: 4, end: 6, repeat: true };
const frames: Point[][] = [[[0, 1, 2]], [[-1, 3, 6]]];

it("uses an inclusive loop with no wrap-around blend even after dropped frames", () => {
  expect(framePosition(loop, 5, 0.5)).toBe(5.5);
  expect(framePosition(loop, 5, 1.75)).toBe(6);
  expect(framePosition(loop, 5, 302.5)).toBe(4.5);
  expect(framePosition({ ...loop, repeat: false }, 5, 302.5)).toBe(6);
});

it("preserves sample identity at exact frames and never edits source positions", () => {
  expect(scenePoints(frames, 1)).toBe(frames[1]);
  expect(scenePoints(frames, 0.25)).toEqual([[-0.25, 1.5, 3]]);
  expect(frames[0]).toEqual([[0, 1, 2]]);
});

it.each([NaN, Infinity, -1])("rejects invalid positions or elapsed frames (%s)", (value) => {
  expect(() => framePosition(loop, 4, value)).toThrow(RangeError);
  expect(() => scenePoints(frames, value)).toThrow(RangeError);
});

it("refuses reversed windows and positions outside the clip", () => {
  expect(() => framePosition({ ...loop, end: 3 }, 4, 0)).toThrow(RangeError);
  expect(() => framePosition(loop, 3, 0)).toThrow(RangeError);
  expect(() => scenePoints(frames, 1.01)).toThrow(RangeError);
});

it("holds the first frame on a reverse loop without blending the cut", () => {
  const at = (t: number, smooth = true) =>
    replayPosition(loop, { from: 6, returning: false }, t, "Reverse", smooth);
  expect(at(0.15, false).position).toBe(6);
  expect(at(0.25).position).toBe(5.75);
  expect(at(2.75).position).toBe(4);
  expect(at(3).position).toBe(6);
  expect(at(3003.75).position).toBe(5.25);
});

it("visits each turning point once and can start on the return leg", () => {
  const at = (t: number) =>
    replayPosition(loop, { from: 4, returning: false }, t, "Out and Back", true);
  expect([0, 1, 2, 3, 4, 5].map((t) => at(t).position)).toEqual([4, 5, 6, 5, 4, 5]);
  expect(at(2.25)).toEqual({ position: 5.75, returning: true, done: false });
  expect(at(4000.5)).toEqual(at(0.5));
  const back = (t: number) => replayPosition(
    { ...loop, repeat: false }, { from: 5, returning: true }, t, "Out and Back", true,
  );
  expect(back(0.5).position).toBe(4.5);
  expect(back(50)).toMatchObject({ position: 4, done: true });
});

it("distinguishes arriving at the start from leaving it", () => {
  const atStart = (repeat: boolean, returning: boolean) =>
    replayPosition({ ...loop, repeat }, { from: loop.start, returning }, 0, "Out and Back", true);
  expect(atStart(false, true)).toEqual({ position: loop.start, done: true, returning: false });
  expect(atStart(true, true)).toEqual(atStart(false, false));
  expect(atStart(false, false).done).toBe(false);
});

it("rejects invalid starts and skips motion in a single-frame range", () => {
  for (const from of [-1, 3, 4.5, 7, Infinity, NaN]) {
    for (const direction of ["Forward", "Reverse", "Out and Back"] as const)
      expect(() => replayPosition(loop, { from, returning: false }, 0, direction, true)).toThrow();
  }
  expect(replayPosition({ ...loop, end: 4 }, { from: 4, returning: false }, 5, "Out and Back", true))
    .toMatchObject({ position: 4, done: true });
});
