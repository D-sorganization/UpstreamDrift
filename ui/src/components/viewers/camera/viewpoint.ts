import { createContext, useContext } from "react";
import type { Vector3 } from "three";

/** Narrow interface to the replay's perspective camera and orbit controls. */
export interface ReplayOrbit {
  object: { position: Vector3; fov?: number; aspect?: number; zoom?: number; updateProjectionMatrix?: () => void };
  target: Vector3;
  enableDamping: boolean;
  update: () => unknown;
  reset: () => void;
}

/**
 * A replay provides its state setter here to receive the scene's orbit controls
 * and draw on demand. Live capture provides nothing and keeps its render loop.
 */
export const OrbitReady = createContext<((orbit: ReplayOrbit | null) => void) | null>(null);
export const useReplayOrbit = () => useContext(OrbitReady);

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
