import { expect, it } from "vitest";
import type { KinematicsDocument } from "../kinematicsDocument";
import { assign, buildSheet, CUES, PHASES, sides } from "./positions";

const clip: KinematicsDocument = {
  schema_version: "kinematics-3d/1", frame_rate_hz: 200, up_axis: "z",
  joints: [{ name: "Tip", parent: "Wrist" }, { name: "Wrist", parent: null }],
  frames: [[[2, 0, 0], [0, 0, 0]], [[0, -2, 0], [0, 0, 0]], [[0, 0, 2], [0, 0, 0]]],
};

it("allows sparse out-of-order marking, correction and removal", () => {
  const impact = assign(new Map(), 7, 2, 3);
  const top = assign(impact, 4, 0, 3);
  expect(impact.size).toBe(1);
  expect(assign(top, 4, 1, 3).get(4)).toBe(1);
  expect(assign(top, 7, null, 3).has(7)).toBe(false);
  expect(PHASES).toHaveLength(10);
  expect(CUES).toHaveLength(PHASES.length);
});

it("rejects ties, reversals and invalid or invented frames", () => {
  const marks = assign(new Map(), 4, 1, 3);
  for (const phase of [1, 6, 10]) expect(() => assign(marks, phase, 1, 3)).toThrow(/P4/);
  expect(() => assign(marks, 1, 2, 3)).toThrow(/P4/);
  expect(() => assign(marks, 7, 0, 3)).toThrow(/P4/);
  for (const i of [-1, 1.2, NaN, 3]) expect(() => assign(marks, 7, i, 3)).toThrow(RangeError);
  for (const p of [0, 2.4, 11]) expect(() => assign(marks, p, 0, 3)).toThrow(RangeError);
});

it("uses one scale, actual timestamps and only a marked impact for offsets", () => {
  const marks = new Map([[4, 0], [7, 1], [10, 2]]);
  const { cards, links } = buildSheet(clip, marks);
  expect(links).toEqual([[1, 0]]);
  expect(cards[0]).toBeNull();
  expect(cards[3]?.offset).toBe(-5);
  expect(cards[6]?.ms).toBe(5);
  expect(cards[9]?.offset).toBe(5);
  const [tip, root] = cards[3]!.points;
  const [other, wrist] = cards[6]!.points;
  expect(tip[0] - root[0]).toBeCloseTo(other[2] - wrist[2]);
  expect(cards[9]!.points[0][1]).toBeLessThan(root[1]);
  expect(buildSheet(clip, new Map([[2, 1]])).cards[1]?.offset).toBeNull();
});

it("honours Y-up clips and excludes arbitrary joint names from the drawing model", () => {
  const sheet = buildSheet({ ...clip, up_axis: "y" }, new Map([[7, 2]]));
  const [tip, root] = sheet.cards[6]!.points;
  expect(tip[2]).toBeGreaterThan(root[2]);
  expect(JSON.stringify(sheet)).not.toContain("Wrist");
});

// Right × up points at the viewer of any picture that is not mirrored.
it.each([
  { up: "z", height: [0, 0, 1], rightHander: [0, -1, 0] },
  { up: "y", height: [0, 1, 0], rightHander: [0, 0, 1] },
] as const)("shows either hand from the front with the target along +X: $up up", ({ up, height, rightHander }) => {
  const [right, left, line] = sides(up).map(({ label }) => {
    const axis = "XYZ".indexOf(label[1]);
    return [0, 1, 2].map((i) => i === axis ? (label[0] === "+" ? 1 : -1) : 0);
  });
  const viewer = ([a, b, c]: number[], [d, e, f]: readonly number[]) =>
    [b * f - c * e, c * d - a * f, a * e - b * d].map((n) => n + 0);
  expect(viewer(right, height)).toEqual(rightHander);
  expect(viewer(left, height)).toEqual(rightHander.map((n) => 0 - n));
  expect(viewer(line, height)).toEqual([-1, 0, 0]); // Behind the ball, looking along +X.
});
