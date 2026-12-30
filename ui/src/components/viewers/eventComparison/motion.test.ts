import { expect, it } from "vitest";
import type { KinematicsDocument, Point } from "../kinematicsDocument";
import { elapsed, nearest, series, traceIndices } from "./motion";

const clip: KinematicsDocument = {
  schema_version: "kinematics-3d/1",
  frame_rate_hz: 100,
  up_axis: "z",
  joints: [{ name: "Hand", parent: null }],
  frames: [[[2, 3, 4]], [[5, 7, 3]], [[2, 3, 8]]],
};

it("lines up different events by elapsed time without stretching either clip", () => {
  const ms = elapsed(3, 1, 200);
  expect(ms).toBe(10);
  expect(nearest(clip, 1, ms)).toEqual({ index: 2, offset: 0 });
  expect(nearest(clip, 1, -10)).toEqual({ index: 0, offset: 0 });
  expect(nearest(clip, 1, 0)).toEqual({ index: 1, offset: 0 });
});

it("breaks ties toward the earlier sample and never extrapolates", () => {
  expect(nearest(clip, 1, 5)).toEqual({ index: 1, offset: -5 });
  expect(nearest(clip, 1, -5)).toEqual({ index: 0, offset: -5 });
  expect(nearest(clip, 1, 6)).toEqual({ index: 2, offset: 4 });
  expect(nearest(clip, 1, 10.01)).toBeNull();
  expect(nearest(clip, 1, -10.01)).toBeNull();
});

it("respects Y-up and Z-up origins and joint selection independently", () => {
  const yUp: KinematicsDocument = {
    ...clip, up_axis: "y",
    joints: [...clip.joints, { name: "Wrist", parent: "Hand" }],
    frames: clip.frames.map(([[x, y, z]]) => [[0, 0, 0], [x + 3, z - 2, -y] as Point]),
  };
  expect(series(clip, 0, 1, "height")).toEqual([1, 0, 5]);
  expect(series(yUp, 1, 1, "height")).toEqual([1, 0, 5]);
  expect(series(clip, 0, 1, "horizontal")).toEqual([5, 0, 5]);
  expect(series(yUp, 1, 1, "horizontal")).toEqual([5, 0, 5]);
});

it("rejects invalid indices, rates and time values", () => {
  expect(() => elapsed(1, 0, 0)).toThrow(RangeError);
  expect(() => nearest(clip, 3, 1)).toThrow(RangeError);
  expect(() => nearest(clip, 1, NaN)).toThrow(RangeError);
  expect(() => series(clip, -1, 1, "height")).toThrow(RangeError);
  expect(() => series(clip, 0, 1.5, "height")).toThrow(RangeError);
});

it("includes endpoints and short extremes in chronological order", () => {
  const values = Array<number>(10000).fill(0);
  values[3001] = 12;
  values[3002] = -4;
  const indices = traceIndices(values);
  expect(indices.length).toBeLessThan(1300);
  expect(indices).toEqual([...new Set(indices)].sort((a, b) => a - b));
  expect(indices).toEqual(expect.arrayContaining([0, 3001, 3002, 9999]));
  expect(traceIndices([0])).toEqual([0]);
});
