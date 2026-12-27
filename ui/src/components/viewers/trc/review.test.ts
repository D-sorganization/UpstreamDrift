import { expect, it } from "vitest";
import { parseKinematicsDocument } from "../kinematicsDocument";
import { inspectTrc, reviewClip } from "./review";

const file = [
  "PathFileType\t4\t(X/Y/Z)\tprivate.trc",
  "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits",
  "100\t100\t4\t1\tmm",
  "Frame#\tTime\tHand\t\t",
  "\t\tX1\tY1\tZ1",
  "",
  "41\t1.200000\t100\t200\t300",
  "42\t1.210000\t101\tNaN\t301",
  "43\t1.220000\t120\t250\t350",
  "44\t1.230000\t123\t230\t340",
].join("\n");

it("separates complete spans and converts the selected one to a local clip", () => {
  const source = inspectTrc("\uFEFF" + file.replace(/\n/g, "\r\n"));
  expect(source.spans).toEqual([{ start: 0, end: 0 }, { start: 2, end: 3 }]);
  expect(source.missing).toBe(1);
  expect(source.firstFrame).toBe(41);
  expect(source.times[2]).toBe(1.22);
  const clip = reviewClip(source, 1, "z");
  expect(parseKinematicsDocument(clip)).toEqual(clip);
  expect(clip.joints).toEqual([{ name: "Hand", parent: null }]);
  expect(clip.frames[0][0][0]).toBeCloseTo(0.12);
  expect(clip.frames).toHaveLength(2);
  expect(JSON.stringify(clip)).not.toContain("private");
  expect(() => reviewClip(source, 2, "y")).toThrow(RangeError);
});

it("keeps explicit gaps, single rows and centimetres distinct", () => {
  const source = inspectTrc(file.replace("NaN", "").replace("mm", "cm"));
  expect(reviewClip(source, 0, "y").frames).toEqual([[[1, 2, 3]]]);
  expect(inspectTrc(file.replace("NaN", "230")).spans).toEqual([{ start: 0, end: 3 }]);
});

it("opens exports that end rows in a tab or the file in blank lines", () => {
  const tabbed = file.replace(/(300|301|350|340)$/gm, "$1\t") + "\n\n  \n";
  expect(inspectTrc(tabbed)).toEqual(inspectTrc(file));
  expect(() => inspectTrc(file.replace("43\t1.220000", "\n43\t1.220000"))).toThrow(/Frame count/);
});

it.each([
  ["(X/Y/Z)", "(Z/X/Y)"], ["DataRate", "CameraRate"], ["mm", "inch"],
  ["4\t1\tmm", "3\t1\tmm"], ["X1", "Z1"], ["Hand", ""],
  ["42\t", "43\t"], ["1.210000", "1.2"], ["1.22", "1.27"],
  ["301", "Infinity"], ["301", "0xff"], ["301", "1\t2"], ["100\t100", "0\t100"],
])("rejects malformed exports changing %s to %s", (before, after) => {
  expect(() => inspectTrc(file.replace(before, after))).toThrow();
});
