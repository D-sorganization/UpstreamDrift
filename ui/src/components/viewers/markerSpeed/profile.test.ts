import { expect, it } from "vitest";
import type { KinematicsDocument, Point } from "../kinematicsDocument";
import { profile, speedBins } from "./profile";

const data: KinematicsDocument = {
  schema_version: "kinematics-3d/1", frame_rate_hz: 2, up_axis: "z",
  joints: [{ name: "Tip", parent: null }],
  frames: [[[0, 0, 0]], [[3, 4, 0]], [[0, 0, 0]], [[0, 0, 2]]],
};

it("uses consecutive 3D chords even on a return to the start", () => {
  const values = profile(data, 0, 0, 3);
  expect(values.speeds).toEqual([10, 10, 4]);
  expect(values.total).toBe(12);
  expect(values.mean).toBe(8);
  expect(values.peak).toBe(10);
  expect(values.firstPeak).toBe(1);
  expect(values.ties).toBe(2);
});

it("limits the computation to the inclusive playback range", () => {
  const values = profile(data, 0, 2, 3);
  expect(values.firstPeak).toBe(3);
  expect(values.speeds).toEqual([4]);
  expect(values.total).toBe(2);
});

it("keeps every interval for the mean, including stationary samples", () => {
  const values = profile({ ...data, frames: [...data.frames, data.frames[3]] }, 0, 0, 4);
  expect(values.mean).toBe(6);
  expect(values.speeds[3]).toBe(0);
  const still = profile({ ...data, frames: [data.frames[1], data.frames[1]] }, 0, 0, 1);
  expect(still.peak).toBe(0);
  expect(still.ties).toBe(1);
});

it("preserves a short maximum while bounding the plotted sample count", () => {
  const speeds = Array<number>(10001).fill(0);
  speeds[5512] = 99;
  speeds[5513] = 99;
  const bins = speedBins(speeds);
  expect(bins.length).toBeLessThanOrEqual(360);
  expect(bins[0].start).toBe(0);
  expect(bins[bins.length - 1].end).toBe(speeds.length);
  expect(bins.find(({ speed }) => speed === 99)?.index).toBe(5512);
  expect(bins.every((bin, i) => !i || bin.start === bins[i - 1].end)).toBe(true);
});

it("refuses invalid selections or unrepresentable motion", () => {
  for (const [joint, start, end] of [[1, 1, 2], [0, 2, 2], [0, -1, 1], [0, 0, 1.5], [0, 1, 4]])
    expect(() => profile(data, joint, start, end)).toThrow(RangeError);
  const huge: Point[][] = [[[1e308, 0, 0]], [[-1e308, 0, 0]]];
  expect(() => profile({ ...data, frames: huge }, 0, 0, 1)).toThrow(RangeError);
});
