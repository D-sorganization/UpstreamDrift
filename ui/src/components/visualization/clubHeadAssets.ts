/**
 * Loads the committed club heads (GCV-11, issue #11717).
 *
 * The files and their `provenance.json` live at the repository root under
 * `assets/club_heads/` and are shared with the desktop adapter; Vite emits them
 * as URL assets and fetches happen lazily, one head at a time.
 */

import type { Group } from 'three';
import provenance from '../../../../assets/club_heads/provenance.json';
import {
  buildClubHeadData,
  libraryNameFor,
  type ClubHeadData,
  type ClubHeadSpec,
} from './clubHeadGeometry';

interface ProvenanceEntry {
  path: string;
  loft_deg: number;
  lie_deg: number;
  club_type: string;
}

const HEAD_URLS = import.meta.glob(
  '../../../../assets/club_heads/*.{stl,glb}',
  { query: '?url', import: 'default' },
) as Record<string, () => Promise<string>>;

const driver = provenance.cad_pipeline_assets['driver-head-460cc'];
export const driverTipHeight = driver.sole_to_origin_m + driver.bore_floor_m;
export type LoadedHead = ClubHeadData | { spec: ClubHeadSpec; scene: Group };

async function mountedDriver(bytes: ArrayBuffer, spec: ClubHeadSpec): Promise<LoadedHead> {
  const { GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js');
  const { scene } = await new GLTFLoader().parseAsync(bytes, '');
  // Shaft +Z, toe +Y to shaft +Y, toe +Z. The negative determinant
  // tells the renderer to reverse front faces and preserves split normals.
  scene.scale.y = -1;
  scene.rotation.x = -Math.PI / 2;
  scene.position.y = driver.sole_to_origin_m;
  return { spec, scene };
}

const cache = new Map<string, Promise<LoadedHead>>();

/** Spec and repo-relative asset path for a club alias such as `iron7`. */
export function clubHeadEntry(club: string): { spec: ClubHeadSpec; path: string } {
  const libraryName = libraryNameFor(club);
  if (libraryName === 'Driver 10.5°') {
    return {
      path: driver.files.glb.path,
      spec: { libraryName, loftDeg: driver.loft_deg, lieDeg: driver.lie_deg, clubType: 'Driver' },
    };
  }
  const entry = (provenance.heads as Record<string, ProvenanceEntry>)[libraryName];
  if (!entry) throw new Error(`no committed head STL for ${libraryName}`);
  return {
    path: entry.path,
    spec: {
      libraryName,
      loftDeg: entry.loft_deg,
      lieDeg: entry.lie_deg,
      clubType: entry.club_type,
    },
  };
}

/** Fetch, parse and place the head for `club`; results are cached per club. */
export function loadClubHead(club: string): Promise<LoadedHead> {
  const { spec, path } = clubHeadEntry(club);
  let pending = cache.get(spec.libraryName);
  if (!pending) {
    const key = Object.keys(HEAD_URLS).find((k) => k.endsWith(path));
    if (!key) return Promise.reject(new Error(`Head asset not bundled: ${path}`));
    pending = HEAD_URLS[key]()
      .then((url) => fetch(url))
      .then((res) => {
        if (!res.ok) throw new Error(`club head fetch failed: ${res.status}`);
        return res.arrayBuffer();
      })
      .then((buf): LoadedHead | Promise<LoadedHead> =>
        path === driver.files.glb.path ? mountedDriver(buf, spec) : buildClubHeadData(buf, spec),
      );
    cache.set(spec.libraryName, pending);
    pending.catch(() => cache.delete(spec.libraryName));
  }
  return pending;
}
