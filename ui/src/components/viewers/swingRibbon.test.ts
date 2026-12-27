import { describe, expect, it } from "vitest";
import { buildSwingRibbon, MAX_RIBBON_SAMPLES, type SwingRibbonRequest } from "./swingRibbon";
import type { Point } from "./kinematicsDocument";

const JOINTS = [{ name: "Grip" }, { name: "Clubhead" }, { name: "Hip" }];
// 6 recorded frames: Grip moves inward (-x), Clubhead moves outward (+x).
const FRAMES: Point[][] = Array.from({ length: 6 }, (_, i) => [
  [-i * 0.1, 1, 0],
  [i * 0.2, 1.2, 0],
  [0, 0.9, 0],
]);

const base = {
  frames: FRAMES,
  joints: JOINTS,
  markerA: "Grip",
  markerB: "Clubhead",
  start: 0,
  end: 5,
  frame: 5,
  windowFrames: 3,
};

describe("buildSwingRibbon (#17749)", () => {
  it("traces two markers over the trailing window ending at the recorded frame", () => {
    const ribbon = buildSwingRibbon(base);
    expect(ribbon.firstFrame).toBe(3);
    expect(ribbon.lastFrame).toBe(5);
    expect(ribbon.frameCount).toBe(3);
    expect(ribbon.samples.map((s) => s.frame)).toEqual([3, 4, 5]);
    expect(ribbon.samples[0].a).toEqual(FRAMES[3][0]);
    expect(ribbon.samples[0].b).toEqual(FRAMES[3][1]);
    // Recorded endpoints are copies, not aliases into the clip.
    expect(ribbon.samples[0].a).not.toBe(FRAMES[3][0]);
  });

  it("respects the loop start and shrinks deterministically on reverse scrub", () => {
    const atStart = buildSwingRibbon({ ...base, frame: 1, windowFrames: 10 });
    expect([atStart.firstFrame, atStart.lastFrame]).toEqual([0, 1]);
    const looped = buildSwingRibbon({ ...base, start: 2, frame: 3, windowFrames: 10 });
    expect([looped.firstFrame, looped.lastFrame]).toEqual([2, 3]);
    const scrubbedBack = buildSwingRibbon({ ...base, frame: 3 });
    expect(scrubbedBack.samples.map((s) => s.frame)).toEqual([1, 2, 3]);
  });

  it("bounds geometry by decimating evenly and always keeping the current frame", () => {
    const ribbon = buildSwingRibbon({ ...base, windowFrames: 6, maxSamples: 2 });
    expect(ribbon.samples).toHaveLength(2);
    expect(ribbon.samples[ribbon.samples.length - 1].frame).toBe(5);
    expect(ribbon.frameCount).toBe(6); // effective span, before decimation
    expect(MAX_RIBBON_SAMPLES).toBeGreaterThanOrEqual(2);
  });

  it("builds an illustrative connecting surface only between recorded samples", () => {
    const ribbon = buildSwingRibbon(base);
    // 2 quads x 2 triangles x 3 vertices, all endpoints are recorded samples.
    expect(ribbon.triangles).toHaveLength(12);
    const recorded = new Set(FRAMES.flat().map((p) => p.join(",")));
    for (const vertex of ribbon.triangles) expect(recorded.has(vertex.join(","))).toBe(true);
    expect(ribbon.triangles.slice(0, 3)).toEqual([
      ribbon.samples[0].a,
      ribbon.samples[0].b,
      ribbon.samples[1].b,
    ]);
  });

  it("returns no surface for a single-sample window", () => {
    const ribbon = buildSwingRibbon({ ...base, windowFrames: 1 });
    expect(ribbon.samples).toHaveLength(1);
    expect(ribbon.triangles).toEqual([]);
  });

  it.each([
    ["same markers", { markerB: "Grip" }],
    ["unknown marker", { markerA: "Nope" }],
    ["blank marker", { markerB: "  " }],
    ["boolean window", { windowFrames: true }],
    ["NaN frame", { frame: Number.NaN }],
    ["infinite frame", { frame: Number.POSITIVE_INFINITY }],
    ["fractional frame", { frame: 2.5 }],
    ["frame before loop start", { start: 3, frame: 2 }],
    ["frame after loop end", { frame: 6 }],
    ["zero window", { windowFrames: 0 }],
    ["negative maxSamples", { maxSamples: -1 }],
    ["maxSamples above cap", { maxSamples: MAX_RIBBON_SAMPLES + 1 }],
    ["start after end", { start: 4, end: 2, frame: 4 }],
  ])("rejects %s", (_label, change) => {
    const request = { ...base, ...change } as unknown as SwingRibbonRequest;
    expect(() => buildSwingRibbon(request)).toThrow();
  });

  it("rejects non-finite recorded points inside the window", () => {
    const frames = FRAMES.map((f) => f.map((p) => [...p] as Point));
    frames[4][0] = [Number.NaN, 1, 0];
    expect(() => buildSwingRibbon({ ...base, frames })).toThrow(/finite/);
  });
});
