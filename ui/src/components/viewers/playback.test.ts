import { expect, it } from "vitest";
import { framePosition, scenePoints } from "./playback";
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
