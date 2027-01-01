import { expect, it } from "vitest";
import { fitToScene, parseKinematicsDocument } from "./kinematicsDocument";

const HEAD = { name: "Head", parent: "Hip" }; // Listed before its parent.
const HIP = { name: "Hip", parent: null };
const HIP_AT = [4, 1, 1];
const FRAMES = [1, 1.5].map((y) => [[4, y, 3], HIP_AT]);
const VALID = {
  schema_version: "kinematics-3d/1",
  frame_rate_hz: 59.94,
  up_axis: "z",
  joints: [HEAD, HIP],
  frames: FRAMES,
};
const parse = (change: object) => () =>
  parseKinematicsDocument({ ...VALID, ...change });
const head = (change: object) => ({ joints: [{ ...HEAD, ...change }, HIP] });
const hip = (change: object) => ({ joints: [HEAD, { ...HIP, ...change }] });
const point = (value: unknown) => ({ frames: [FRAMES[0], [[1, 1, 1], value]] });

it("returns every field of a valid document", () => {
  expect(parseKinematicsDocument(VALID)).toEqual(VALID);
});

it.each<[string, object, string]>([
  ["unknown version", { schema_version: "kinematics-3d/2" }, "schema_version"],
  ["unknown key", { units: "mm" }, "document.units"],
  ["zero rate", { frame_rate_hz: 0 }, "frame_rate_hz"],
  ["infinite rate", { frame_rate_hz: 1 / 0 }, "frame_rate_hz"],
  ["unknown up axis", { up_axis: "x" }, "up_axis"],
  ["unknown joint key", head({ mass: 1 }), "joints[0].mass"],
  ["blank joint name", head({ name: " " }), "joints[0].name"],
  ["duplicate joint", hip({ name: "Head" }), "joints[1].name"],
  ["missing parent", head({ parent: undefined }), "joints[0].parent"],
  ["unknown parent", hip({ parent: "Tail" }), "joints[1].parent"],
  ["parent cycle", hip({ parent: "Head" }), "joints[0].parent"],
  ["missing frame list", { frames: null }, "frames"],
  ["short frame", { frames: [FRAMES[0], [[0, 0, 0]]] }, "frames[1]"],
  ["non-finite coordinate", point([0, NaN, 0]), "frames[1][1]"],
])("rejects a document with a %s", (_name, change, path) => {
  expect(parse(change)).toThrow(TypeError);
  expect(parse(change)).toThrow(`${path} `);
});

it("stands a z-up clip on the floor of the y-up scene", () => {
  const place = fitToScene(parseKinematicsDocument(VALID));
  const near = (point: number[]) => point.map((v) => expect.closeTo(v, 6));
  // The 2 m tall clip scales to 0.95, and document +y becomes scene -z.
  expect(place([4, 1, 3])).toEqual(near([0, 0.95, 0.11875]));
  expect(place([4, 1.5, 3])).toEqual(near([0, 0.95, -0.11875]));
  // A clip without any extent has no scale of its own.
  const still = parse({ up_axis: "y", joints: [HIP], frames: [[[2, 5, 7]]] })();
  expect(fitToScene(still)([2, 5, 7])).toEqual([0, 0, 0]);
});
