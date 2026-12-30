/** SwingLab course backdrop modes (#17980): pure specs plus deterministic persistence.
 * All assets are synthetic/procedural (zero private capture data). The viewer
 * builds meshes from these specs; this module never touches the DOM or THREE.
 * Storage is injected (Law of Demeter) so tests and storage-less contexts work. */

export const BACKDROP_MODES = Object.freeze(['studio-dark', 'studio-light', 'parkland']);
export const DEFAULT_BACKDROP_MODE = 'studio-dark';
export const BACKDROP_STORAGE_KEY = 'swinglab.backdrop.v1';

/** Precondition: `mode` is one of BACKDROP_MODES (surrounding space is trimmed). Throws otherwise. */
export function normalizeBackdropMode(mode) {
  const value = typeof mode === 'string' ? mode.trim() : mode;
  if (!BACKDROP_MODES.includes(value)) {
    throw new Error(`backdrop mode must be one of ${BACKDROP_MODES.join(', ')}, got ${JSON.stringify(mode)}`);
  }
  return value;
}

const freezeSpec = (spec) => Object.freeze({
  ...spec,
  fog: spec.fog ? Object.freeze(spec.fog) : null,
  lighting: Object.freeze(spec.lighting),
  grid: Object.freeze(spec.grid),
  fairway: Object.freeze(spec.fairway),
  green: Object.freeze(spec.green),
  skyDome: Object.freeze(spec.skyDome),
});

/** Postcondition: a frozen spec, freshly built per call, so callers cannot mutate shared state. */
export function resolveBackdrop(mode) {
  const resolved = normalizeBackdropMode(mode);
  const base = {
    mode: resolved,
    sky: 0x0f1a21,
    fog: null,
    lighting: { sunIntensity: 0.35, hemisphereIntensity: 0.55 },
    grid: { visible: true },
    fairway: { visible: false, mowStripes: 0, lengthM: 0, widthM: 0 },
    green: { visible: false, flagVisible: false, distanceM: 0 },
    skyDome: { visible: false },
  };
  if (resolved === 'studio-light') {
    return freezeSpec({
      ...base, sky: 0xdfe8ea,
      lighting: { sunIntensity: 0.7, hemisphereIntensity: 1.0 },
    });
  }
  if (resolved === 'parkland') {
    return freezeSpec({
      ...base, sky: 0x9fc7e8,
      fog: { color: 0xbdd8ee, nearM: 12, farM: 55 },
      lighting: { sunIntensity: 1.15, hemisphereIntensity: 0.6 },
      grid: { visible: false },
      // A low, distant fairway: the subject keeps >85% of the viewport clear.
      fairway: { visible: true, mowStripes: 12, lengthM: 44, widthM: 20 },
      green: { visible: true, flagVisible: true, distanceM: 18 },
      skyDome: { visible: true },
    });
  }
  return freezeSpec(base);
}

/** Stored mode wins; missing, corrupt or denied storage falls back to the default. Never throws. */
export function loadBackdropMode(storage) {
  try {
    return normalizeBackdropMode(storage?.getItem(BACKDROP_STORAGE_KEY));
  } catch {
    return DEFAULT_BACKDROP_MODE;
  }
}

/** Precondition: `mode` is valid (throws like normalizeBackdropMode). No storage is a no-op. */
export function saveBackdropMode(storage, mode) {
  const value = normalizeBackdropMode(mode);
  try { storage?.setItem(BACKDROP_STORAGE_KEY, value); } catch { /* persistence is best-effort */ }
}
