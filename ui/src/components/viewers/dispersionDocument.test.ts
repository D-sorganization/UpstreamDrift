import { expect, it } from "vitest";
import { parseDispersionDocument } from "./dispersionDocument";

const SHOT = { carry_m: 210.5, offline_m: -4.2, series: "Driver" };
const ELLIPSE = {
  center_carry_m: 208,
  center_offline_m: 1,
  major_axis_m: 30,
  minor_axis_m: 12,
  angle_rad: 0.2,
};
const VALID = {
  schema_version: "dispersion-chart/1",
  shots: [SHOT, { carry_m: 205, offline_m: 6 }],
  target: { carry_m: 215, offline_m: 0 },
  ellipse: ELLIPSE,
};

it("returns every field of a valid document", () => {
  expect(parseDispersionDocument(VALID)).toEqual(VALID);
});

it("reads null optional fields as absent", () => {
  const shots = [{ carry_m: 1, offline_m: 2, series: null }];
  const input = { ...VALID, shots, target: null, ellipse: null };
  expect(parseDispersionDocument(input)).toStrictEqual({
    schema_version: VALID.schema_version,
    shots: [{ carry_m: 1, offline_m: 2 }],
  });
});

it.each<[string, object, RegExp]>([
  ["missing version", { schema_version: undefined }, /schema_version/],
  ["unknown version", { schema_version: "2" }, /schema_version/],
  ["missing shots", { shots: null }, /shots must be an array/],
  ["unknown key", { units: "yd" }, /document\.units/],
  ["null shot", { shots: [null] }, /shots\[0\] must be an object/],
  ["text number", { shots: [SHOT, { ...SHOT, carry_m: "9" }] }, /1\]\.carry_m/],
  ["NaN offline", { shots: [{ ...SHOT, offline_m: NaN }] }, /0\]\.offline_m/],
  ["blank series", { shots: [{ ...SHOT, series: " " }] }, /0\]\.series/],
  ["partial target", { target: { carry_m: 1 } }, /target\.offline_m/],
  ["zero axis", { ellipse: { ...ELLIPSE, minor_axis_m: 0 } }, /minor_axis_m/],
  ["swapped axes", { ellipse: { ...ELLIPSE, minor_axis_m: 31 } }, /at most/],
])("rejects a document with a %s", (_name, change, message) => {
  const input = { ...VALID, ...change };
  expect(() => parseDispersionDocument(input)).toThrow(message);
  expect(() => parseDispersionDocument([input])).toThrow(/must be an object/);
});
