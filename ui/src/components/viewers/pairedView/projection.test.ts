import { expect, it } from "vitest";
import type { Point } from "../kinematicsDocument";
import { fitPair, orientation } from "./projection";

const samples: Point[][] = [[[0, 0, 0]], [[2, 3, 4]]];

it("uses X cross up as the transverse axis in either coordinate system", () => {
  const point = samples[1][0];
  expect(orientation("z", 0)(point)).toEqual([2, -3, 4]);
  expect(orientation("y", 0)(point)).toEqual([2, 4, 3]);
});

it("rotates the target around positive up without mirroring the side view", () => {
  for (const up of ["y", "z"] as const) {
    const turn = orientation(up, 90);
    const target: Point = up === "z" ? [0, 1, 0] : [0, 0, -1];
    expect(turn(target)[0]).toBeCloseTo(1);
    expect(turn([1, 0, 0])[1]).toBeCloseTo(1);
  }
});

it("preserves lengths through oblique rotations and changes of origin", () => {
  const axes = orientation("y", -37);
  const a = axes([0, 0, 0]);
  const b = axes([2, 3, 4]);
  const shifted = axes([12, 23, 34]);
  const start = axes([10, 20, 30]);
  expect(Math.hypot(...b)).toBeCloseTo(Math.sqrt(29));
  b.forEach((v, i) => expect(v - a[i]).toBeCloseTo(shifted[i] - start[i]));
});

it("uses one fixed scale and height reference for the entire clip", () => {
  const { locate, scale } = fitPair(samples, orientation("y", 0));
  const from = locate(samples[0][0]);
  const to = locate(samples[1][0]);
  expect(to[0] - from[0]).toBeCloseTo(2 * scale);
  expect(to[1] - from[1]).toBeCloseTo(4 * scale);
  expect(from[2] - to[2]).toBeCloseTo(3 * scale);
  for (const [x, side, y] of [from, to]) {
    expect(Math.max(Math.abs(x - 200), Math.abs(side - 200))).toBeLessThan(190);
    expect(Math.abs(y - 160)).toBeLessThan(150);
  }
});

it("centres a single stationary point and rejects invalid geometry", () => {
  const axes = orientation("z", 0);
  expect(fitPair([samples[1]], axes).locate([2, 3, 4])).toEqual([200, 200, 160]);
  expect(() => fitPair([], axes)).toThrow(RangeError);
  expect(() => orientation("y", NaN)).toThrow(RangeError);
  expect(() => fitPair([[[Infinity, 0, 0]]], axes)).toThrow(RangeError);
});

const cross = ([a, b, c]: readonly number[], [d, e, f]: readonly number[]) =>
  [b * f - c * e, c * d - a * f, a * e - b * d];
const dot = (a: readonly number[], b: readonly number[]) => a.reduce((sum, value, i) => sum + value * b[i], 0);

// A viewer stands on the right × up side of any picture that is not mirrored.
it.each([
  { up: "z", left: false, target: [0, 1, 0], height: [0, 0, 1] },
  { up: "z", left: true, target: [0, 1, 0], height: [0, 0, 1] },
  { up: "y", left: false, target: [0, 0, -1], height: [0, 1, 0] },
  { up: "y", left: true, target: [0, 0, -1], height: [0, 1, 0] },
] as const)("views the golfer from the front and from behind the ball: $up up, left $left",
  ({ up, left, target, height }) => {
    const { locate, scale } = fitPair(samples, orientation(up, 90), left);
    const origin = locate([0, 0, 0]);
    const basis: Point[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    // The source direction that moves right in one panel.
    const right = (panel: 0 | 1) =>
      basis.map((axis) => (locate(axis)[panel] - origin[panel]) / scale);
    // Facing the ball, the target is on a right-hander's left.
    const toes = cross(target, height)
      .map((value) => left ? -value : value);
    expect(dot(cross(right(0), height), toes)).toBeCloseTo(1);
    expect(dot(cross(right(1), height), target)).toBeCloseTo(-1);
  });
