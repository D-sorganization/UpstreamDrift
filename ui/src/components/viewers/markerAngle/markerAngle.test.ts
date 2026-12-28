import { expect, it } from "vitest";
import type { Point } from "../kinematicsDocument";
import { angleTrace } from "./markerAngle";

const zero: Point = [0, 0, 0];
const x: Point = [1, 0, 0];
const pose = (tip: Point) => [x, zero, tip];

it("measures in 3D with the second point at the vertex", () => {
  const frames = [pose(x), pose([1, 0, 1]), pose([0, -3, 4]), pose([-3, 0, 0])];
  expect(angleTrace(frames, [0, 1, 2])).toEqual([0, 45, 90, 180]);
  expect(angleTrace(frames, [2, 1, 0])).toEqual([0, 45, 90, 180]);
  expect(angleTrace(frames, [1, 0, 2])).toEqual([null, 90, expect.any(Number), 0]);
});

it("preserves the angle through rigid rotation, reflection and changes of scale", () => {
  for (const size of [1e-280, 1, 1e250]) {
    for (let degrees = 0; degrees <= 180; degrees++) {
      const a = degrees * Math.PI / 180;
      const frame: Point[] = [[size, size, -2 * size], [size, size, -size],
        [size, size * (1 - Math.sin(a)), -size * (1 + Math.cos(a))]];
      expect(angleTrace([frame], [0, 1, 2])[0]).toBeCloseTo(degrees, 9);
    }
  }
});

it("keeps nearly straight samples and breaks only at undefined vectors", () => {
  const huge = Number.MAX_VALUE;
  const [near, ...invalid] = angleTrace([
    pose([-1, 1e-10, 0]), pose(zero), [zero, zero, x],
    [[huge, 0, 0], [-huge, 0, 0], zero],
  ], [0, 1, 2]);
  expect(near).toBeLessThan(180);
  expect(near).toBeCloseTo(180, 6);
  expect(invalid).toEqual([null, null, null]);
});

it("rejects invalid marker choices before measuring a validated clip", () => {
  for (const bad of [0, 2, -1, 3, 1.2, NaN])
    expect(() => angleTrace([pose(x)], [0, bad, 2])).toThrow(RangeError);
  expect(() => angleTrace([], [0, 1, 2])).toThrow(RangeError);
});
