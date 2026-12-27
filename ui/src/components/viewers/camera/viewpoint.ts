import type { Vector3 } from "three";

/** Narrow interface to the replay's perspective camera and orbit controls. */
export interface ReplayOrbit {
  object: { position: Vector3; zoom?: number; updateProjectionMatrix?: () => void };
  target: Vector3;
  enableDamping: boolean;
  update: () => unknown;
  reset: () => void;
}

export function snapshot(orbit: ReplayOrbit) {
  const position = orbit.object.position.toArray();
  const target = orbit.target.toArray();
  const zoom = orbit.object.zoom ?? 1;
  if (![...position, ...target, zoom].every(Number.isFinite) || zoom <= 0)
    throw new RangeError("Invalid camera position or zoom");
  return { position, target, zoom };
}

export type SavedView = ReturnType<typeof snapshot>;

/** Flush old pan and rotation deltas before restoring a precise view. */
export function applyView(orbit: ReplayOrbit, saved: SavedView | null) {
  const damping = orbit.enableDamping;
  orbit.enableDamping = false;
  try {
    orbit.update();
    if (!saved) {
      orbit.reset();
      return;
    }
    orbit.target.fromArray(saved.target);
    const camera = orbit.object;
    camera.position.fromArray(saved.position);
    if (camera.zoom !== undefined) {
      camera.zoom = saved.zoom;
      camera.updateProjectionMatrix?.();
    }
    orbit.update();
  } finally {
    orbit.enableDamping = damping;
  }
}
