/** Geometry on a validated kinematics document. Measurements stay in source metres. */
import type { KinematicsDocument, Point } from './kinematicsDocument';

const AXES = { XY: [0, 1], ZY: [2, 1], ZX: [2, 0], XZ: [0, 2], YZ: [1, 2] } as const;
export type Plane = keyof typeof AXES;
export const WIDTH = 480;
export const HEIGHT = 360;

/** Two elevations, then a plan. Across × up faces the viewer, so XZ would show a Y-up plan from below. */
export function axisPairs(up: KinematicsDocument['up_axis']): Plane[] {
  return up === 'z' ? ['XZ', 'YZ', 'XY'] : ['XY', 'ZY', 'ZX'];
}

/** One transformation per projection, including both the pinned and moving poses. */
export function clipProjection(data: KinematicsDocument, plane: Plane) {
  const [h, v] = AXES[plane];
  let left = Infinity,
    right = -Infinity,
    low = Infinity,
    high = -Infinity;
  for (const frame of data.frames) {
    for (const p of frame) {
      left = Math.min(left, p[h]);
      right = Math.max(right, p[h]);
      low = Math.min(low, p[v]);
      high = Math.max(high, p[v]);
    }
  }
  const scale = Math.min(
    (WIDTH - 56) / Math.max(0.001, right - left),
    (HEIGHT - 84) / Math.max(0.001, high - low),
  );
  const centreX = left / 2 + right / 2;
  const centreY = low / 2 + high / 2;
  const point = (p: Point): [number, number] => [
    WIDTH / 2 + scale * (p[h] - centreX),
    HEIGHT / 2 - scale * (p[v] - centreY),
  ];
  return { point, scale };
}

/** Inclusive, with no samples before the selected interval, even after a backward seek. */
export function historyStart(frame: number, rate: number, milliseconds: number) {
  return Math.max(0, frame - Math.floor((rate * milliseconds) / 1000));
}

/** Signed current minus pinned offsets, with net displacement including hidden depth. */
export function travel(data: KinematicsDocument, joint: number, pin: number, current: number) {
  const start = data.frames[pin][joint];
  const delta = data.frames[current][joint].map((value, i) => value - start[i]);
  return {
    elapsed: ((current - pin) * 1000) / data.frame_rate_hz,
    delta,
    distance: Math.hypot(...delta),
  };
}

export type PoseSettings = {
  camera: Plane | 'orbit';
  joint: number;
  milliseconds: number;
  pin: number | null;
};

export const DEFAULT_POSE: PoseSettings = { camera: 'orbit', joint: 0, milliseconds: 250, pin: null };
