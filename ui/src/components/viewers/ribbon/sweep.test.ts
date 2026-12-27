import { expect, it } from "vitest";
import { fitToScene, type KinematicsDocument, type Point } from "../kinematicsDocument";
import { sweepRange } from "./range";
import { createSweep } from "./sweep";

const data: KinematicsDocument = {
  schema_version: "kinematics-3d/1",
  up_axis: "z",
  frame_rate_hz: 100,
  joints: [
    { name: "inner", parent: null },
    { name: "outer", parent: null },
  ],
  frames: [0, 1, 2, 3].map((i) => [
    [i, i, 1],
    [i, i + 1, 2],
  ]),
};

it("clips only to actual history and the playback start on a fractional clock", () => {
  expect(sweepRange(359, 0, 120, 100)).toEqual({ first: 85, last: 120, limited: false });
  expect(sweepRange(360, 0, 120, 100)).toEqual({ first: 84, last: 120, limited: false });
  expect(sweepRange(360, 100, 120, 100)).toEqual({ first: 100, last: 120, limited: false });
  expect(sweepRange(100, 1, 1, 50)).toEqual({ first: 1, last: 1, limited: false });
  expect(sweepRange(2000, 0, 600, 500)).toEqual({ first: 88, last: 600, limited: true });
});

it("rejects invalid ranges and clocks", () => {
  for (const [rate, start, frame, window] of [
    [0, 0, 0, 100],
    [Infinity, 0, 0, 100],
    [30, -1, 1, 100],
    [30, 2, 1, 100],
    [30, 0, 1.5, 100],
    [30, 0, 1, NaN],
    [30, 0, 1, -1],
  ])
    expect(() => sweepRange(rate, start, frame, window)).toThrow();
});

it("writes both marker paths into reusable geometry, with the same scale and up axis as the scene", () => {
  const sweep = createSweep();
  const place = fitToScene(data);
  const range = sweepRange(100, 1, 3, 50);
  sweep.update({ data, range, a: 1, b: 0, place });
  const positions = sweep.face.getAttribute("position");
  for (const i of [1, 2, 3])
    for (const j of [0, 1]) {
      const expected = place(data.frames[i][1 - j]);
      expected.forEach((v, axis) =>
        expect(positions.getComponent(2 * (i - 1) + j, axis)).toBeCloseTo(v),
      );
    }
  expect(sweep.face.drawRange.count).toBe(12);
  expect(sweep.rails.drawRange.count).toBe(8);
  expect(Array.from(sweep.rails.index!.array.slice(0, 8))).toEqual([0, 2, 1, 3, 2, 4, 3, 5]);
  sweep.update({ data, range: sweepRange(100, 0, 1, 50), a: 0, b: 1, place });
  expect(sweep.face.getAttribute("position")).toBe(positions);
  expect(positions.getX(0)).toBeCloseTo(place(data.frames[0][0])[0]);
  expect(sweep.face.drawRange.count).toBe(6);
  sweep.update({ data, range: sweepRange(100, 0, 0, 50), a: 0, b: 1, place });
  expect(sweep.face.drawRange.count).toBe(0);
  expect(sweep.rails.drawRange.count).toBe(0);
  sweep.dispose();
});

it("rejects bad marker pairs and frame bounds before accessing samples", () => {
  const sweep = createSweep();
  const range = sweepRange(100, 0, 1, 50);
  const place = (p: Point) => p;
  for (const [a, b] of [
    [1, 1],
    [0, -1],
    [0.2, 1],
    [1, 2],
  ])
    expect(() => sweep.update({ data, a, b, range, place })).toThrow();
  expect(() => sweep.update({ data, a: 0, b: 1, range: { ...range, last: 4 }, place })).toThrow();
  sweep.dispose();
});

it("places repeated crossbars on exact recorded frames counting back from the current pose", () => {
  const sweep = createSweep();
  const range = sweepRange(100, 0, 3, 100);
  const source = { data, range, a: 0, b: 1, place: fitToScene(data) };
  sweep.update({ ...source, every: 2 });
  expect(sweep.bars.drawRange.count).toBe(4);
  expect(Array.from(sweep.bars.index!.array.slice(0, 4))).toEqual([6, 7, 2, 3]);
  sweep.update({ ...source, every: 0 });
  expect(sweep.bars.drawRange.count).toBe(0);
  for (const every of [NaN, -1, 1.5]) expect(() => sweep.update({ ...source, every })).toThrow();
  sweep.dispose();
});
