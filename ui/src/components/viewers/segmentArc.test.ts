import { expect, it } from "vitest";
import type { KinematicsDocument, Point } from "./kinematicsDocument";
import { prepareArcs } from "./segmentArc";

const joints = [
  { name: "Tip", parent: "Grip" },
  { name: "Grip", parent: "Base" },
  { name: "Base", parent: null },
  { name: "Ball", parent: null },
];

const data: KinematicsDocument = {
  schema_version: "kinematics-3d/1", frame_rate_hz: 50, up_axis: "z", joints,
  frames: [
    [[2, 0, 0], [1, 0, 0], [0, 0, 0], [0, 3, 4]],
    [[2, 4, 0], [2, 1, 0], [2, 0, 0], [0, 3, 6]],
  ],
};

function length(a: Point, b: Point) {
  return Math.hypot(...a.map((n, i) => n - b[i]));
}

it("handles child-first trees, moving origins and independent roots", () => {
  const original = JSON.stringify(data);
  const pose = prepareArcs(data);
  const { points: [tip, grip, base, ball], fallback } = pose(0.5);
  expect(fallback).toBe(0);
  expect(base).toEqual([1, 0, 0]);
  expect(ball).toEqual([0, 3, 5]);
  expect(length(grip, base)).toBeCloseTo(1, 12);
  expect(length(tip, grip)).toBeCloseTo(2, 12);
  expect(tip[0]).toBeCloseTo(1 + 3 * Math.SQRT1_2);
  expect(tip[1]).toBeCloseTo(3 * Math.SQRT1_2);
  expect(JSON.stringify(data)).toBe(original);
});

it("returns the recorded objects at both ends and refuses out-of-range requests", () => {
  const pose = prepareArcs(data);
  expect(pose(0).points).toBe(data.frames[0]);
  expect(pose(1).points).toBe(data.frames[1]);
  for (const position of [-1, NaN, 1.1]) expect(() => pose(position)).toThrow(RangeError);
});

it("rotates at uniform angular speed without shortening a rigid link", () => {
  const pose = prepareArcs(data);
  for (const weight of [0.01, 0.1, 0.25, 0.72, 0.99]) {
    const [, grip, base] = pose(weight).points;
    expect(Math.atan2(grip[1], grip[0] - base[0])).toBeCloseTo(weight * Math.PI / 2, 12);
    expect(length(grip, base)).toBeCloseTo(1, 12);
  }
});

it("shows the linear fallback for collapsed and opposing links", () => {
  const pose = prepareArcs({ ...data, frames: [
    data.frames[0], [[-1, 0, 0], [-1, 0, 0], [0, 0, 0], [0, 3, 4]],
  ] });
  const result = pose(0.5);
  expect(result.fallback).toBe(2);
  expect(result.points[1]).toEqual([0, 0, 0]);
  expect(result.points[0]).toEqual([0.5, 0, 0]);
  expect(pose(0).fallback).toBe(0);
});

it("interpolates parallel segments without a division by zero", () => {
  const pose = prepareArcs({ ...data, frames: [data.frames[0], data.frames[0]] });
  expect(pose(0.5)).toEqual({ points: data.frames[0], fallback: 0 });
});
