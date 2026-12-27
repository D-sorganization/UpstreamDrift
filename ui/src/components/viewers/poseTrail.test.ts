import { expect, it } from 'vitest';
import { axisPairs, clipProjection, historyStart, travel } from './poseTrail';
import type { KinematicsDocument } from './kinematicsDocument';

const clip: KinematicsDocument = {
  schema_version: 'kinematics-3d/1',
  up_axis: 'z',
  frame_rate_hz: 100,
  joints: [{ name: 'Wrist', parent: null }],
  frames: [[[10, -2, 0]], [[13, 2, 0]], [[10, -2, 12]]],
};

it('keeps up vertical when visible and the two other axes explicit in plan view', () => {
  expect(axisPairs('z')).toEqual(['XZ', 'YZ', 'XY']);
  expect(axisPairs('y')).toEqual(['XY', 'ZY', 'ZX']);
});

// Right-hander from above: the hands go from the toe side to the golfer's right, then behind.
it.each([
  // X points at the target, Z at the toes and the golfer's right is -X.
  { up: 'y', path: [[0, 1, 0.5], [-0.5, 1.2, 0], [0, 1.4, -0.5]] },
  // X points at the golfer's right and Y at the toes.
  { up: 'z', path: [[0, 0.5, 1], [0.5, 0, 1.2], [0, -0.5, 1.4]] },
] as const)('looks down on a $up-up recording in plan view', ({ up, path }) => {
  const frames = path.map(([x, y, z]): [number, number, number][] => [[x, y, z]]);
  const { point } = clipProjection({ ...clip, up_axis: up, frames }, axisPairs(up)[2]);
  const [address, side, behind] = frames.map(([p]) => point(p));
  const turn =
    (side[0] - address[0]) * (behind[1] - address[1]) -
    (side[1] - address[1]) * (behind[0] - address[0]);
  expect(turn).toBeGreaterThan(0); // Clockwise, since screen y runs down.
});

it('has a single scale for the whole clip and converts back to metres', () => {
  const { point, scale } = clipProjection(clip, 'XZ');
  const [x, y] = point(clip.frames[0][0]);
  expect(point(clip.frames[1][0])).toEqual([x + scale * 3, y]);
  expect(point(clip.frames[2][0])).toEqual([x, y - scale * 12]);
  expect(y - 12 * scale).toBeGreaterThan(0);
  expect(x).toBeGreaterThan(0);
  const fixed = clipProjection({ ...clip, frames: clip.frames.slice(0, 1) }, 'YZ');
  expect(fixed.point([10, -2, 0]).every(Number.isFinite)).toBe(true);
  expect(fixed.scale).toBeGreaterThan(0);
});

it('counts only prior samples still inside the chosen time window at fractional rates', () => {
  expect(historyStart(40, 360, 100)).toBe(4);
  expect(historyStart(40, 29.97, 100)).toBe(38);
  expect(historyStart(3, 360, 250)).toBe(0);
  expect(historyStart(11, 240, 0)).toBe(11);
});

it('measures signed time, source offsets and net 3D travel even outside the view plane', () => {
  expect(travel(clip, 0, 1, 2)).toEqual({ elapsed: 10, delta: [-3, -4, 12], distance: 13 });
  expect(travel(clip, 0, 2, 1)).toEqual({ elapsed: -10, delta: [3, 4, -12], distance: 13 });
});
