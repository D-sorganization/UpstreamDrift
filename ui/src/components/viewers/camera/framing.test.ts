import { PerspectiveCamera, Vector3 } from "three";
import { expect, it, vi } from "vitest";
import type { Point } from "../kinematicsDocument";
import { frameMarker } from "./framing";
import { snapshot } from "./viewpoint";

function controls(aspect = 0.52) {
  const object = new PerspectiveCamera(50, aspect, 0.1, 100);
  object.position.set(1, 2, 3);
  object.zoom = 1.2;
  return { object, target: new Vector3(), enableDamping: true, update: vi.fn(), reset: vi.fn() };
}

const frames: Point[][] = [
  [[10, 20, 30]],
  [[-0.6, 0.3, 0.6]],
  [[0.6, 0.7, -0.6]],
  [[0, 0.9, 0]],
  [[0, 30, 40]],
];
const points = { frames, marker: 0, place: (p: Point) => p, start: 1, end: 3 };

it.each([0.52, 1.8])("fits the chosen marker within the visible crop at aspect %s", (aspect) => {
  const orbit = controls(aspect);
  const saved = snapshot(orbit);
  const view = frameMarker(orbit, points, "range");
  expect(snapshot(orbit)).toEqual(saved);
  expect(view.target[0]).toBeCloseTo(0);
  expect(view.target[1]).toBeCloseTo(0.6);
  expect(view.target[2]).toBeCloseTo(0);
  const camera = orbit.object;
  camera.position.fromArray(view.position);
  const target = new Vector3(...view.target);
  expect(
    camera.position
      .clone()
      .sub(target)
      .angleTo(new Vector3(1, 2, 3)),
  ).toBeCloseTo(0);
  camera.zoom = view.zoom;
  camera.updateProjectionMatrix();
  camera.lookAt(target);
  camera.updateMatrixWorld();
  for (const [point] of frames.slice(1, 4)) {
    for (const x of [-0.04, 0.04])
      for (const y of [-0.04, 0.04])
        for (const z of [-0.04, 0.04]) {
          const p = new Vector3(...point).add(new Vector3(x, y, z)).project(camera);
          expect(Math.abs(p.x)).toBeLessThan(1);
          expect(Math.abs(p.y)).toBeLessThan(2 / 3);
          expect(Math.abs(p.z)).toBeLessThan(1);
        }
  }
});

it("keeps zoom and distance when recentering and respects the orbit stop on stills", () => {
  const orbit = controls();
  const one = { ...points, end: 1 };
  const centered = frameMarker(orbit, one, "center");
  expect(centered.target).toEqual(frames[1][0]);
  expect(centered.zoom).toBe(1.2);
  const distance = (p: typeof centered) =>
    new Vector3(...p.position).distanceTo(new Vector3(...p.target));
  expect(distance(centered)).toBeCloseTo(Math.sqrt(14));
  expect(distance(frameMarker(orbit, one, "range"))).toBeCloseTo(0.5);
});

it("rejects invalid marker intervals, unprojectable data and impossible camera fits", () => {
  const orbit = controls();
  for (const bad of [{ marker: 1 }, { start: -1 }, { end: 0 }, { start: 1.1 }, { end: 5 }])
    expect(() => frameMarker(orbit, { ...points, ...bad }, "range")).toThrow(RangeError);
  const place = (): Point => [0, NaN, 0];
  expect(() => frameMarker(orbit, { ...points, place }, "range")).toThrow(RangeError);
  expect(() => frameMarker(controls(0.01), points, "range")).toThrow(RangeError);
  orbit.object.position.copy(orbit.target);
  expect(() => frameMarker(orbit, points, "range")).toThrow(RangeError);
});
