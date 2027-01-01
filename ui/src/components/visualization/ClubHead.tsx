import { useEffect, useMemo, useState, type ReactNode } from 'react';
import * as THREE from 'three';
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { ClubHeadData } from './clubHeadGeometry';
import { loadClubHead, type LoadedHead } from './clubHeadAssets';

interface ClubHeadProps {
  /** Club alias such as `driver`, `iron7` or `wedge56`. */
  club?: string;
  /** Material element shared by the head and hosel meshes. */
  material?: ReactNode;
  onClick?: (e: { stopPropagation: () => void }) => void;
  name?: string;
}

/** Smooth-shaded BufferGeometry for a placed head. */
function toGeometry(data: ClubHeadData): THREE.BufferGeometry {
  const raw = new THREE.BufferGeometry();
  raw.setAttribute('position', new THREE.BufferAttribute(data.positions, 3));
  const welded = mergeVertices(raw, 1e-6);
  const positions = welded.getAttribute('position');
  const uv = new Float32Array(positions.count * 2);
  for (let i = 0; i < positions.count; i++) {
    uv.set([positions.getZ(i) / 0.12, (positions.getY(i) + positions.getX(i) * 0.3) / 0.08], 2 * i);
  }
  welded.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  welded.computeVertexNormals();
  raw.dispose();
  return welded;
}

/**
 * Realistic club head from the committed asset set (issue #11717).
 *
 * The origin is the sole point on the shaft axis; the shaft runs along +y and
 * the face looks along +x with the spec loft and lie. While the asset loads, or
 * if it cannot be loaded, the old box placeholder is drawn so a head is
 * always visible.
 */
export function ClubHead({ club = 'driver', material, onClick, name = 'club_head' }: ClubHeadProps) {
  const [loaded, setLoaded] = useState<{ club: string; data: LoadedHead } | null>(null);

  useEffect(() => {
    let live = true;
    loadClubHead(club)
      .then((d) => live && setLoaded({ club, data: d }))
      .catch(() => undefined); // keep the placeholder when the STL is unavailable
    return () => {
      live = false;
    };
  }, [club]);

  const data = loaded && loaded.club === club ? loaded.data : null;

  const scene = useMemo(() => (data && 'scene' in data ? data.scene.clone() : null), [data]);
  const geometry = useMemo(() => (data && 'positions' in data ? toGeometry(data) : null), [data]);
  useEffect(() => () => geometry?.dispose(), [geometry]);

  if (scene) {
    return <primitive object={scene} name={name} onClick={onClick} dispose={null} />;
  }
  if (!data || !('hosel' in data) || !geometry) {
    return (
      <mesh name={name} position={[0, 0.02, 0]} rotation={[0.3, 0, 0]} onClick={onClick}>
        <boxGeometry args={[0.1, 0.03, 0.08]} />
        {material}
      </mesh>
    );
  }

  const { bottomM, topM, radiusM } = data.hosel;
  return (
    <group name={name} onClick={onClick}>
      <mesh geometry={geometry} name={`${name}_body`}>
        {material}
      </mesh>
      <mesh position={[0, (bottomM + topM) / 2, 0]} name={`${name}_hosel`}>
        <cylinderGeometry args={[0.9 * radiusM, radiusM, topM - bottomM, 16]} />
        {material}
      </mesh>
    </group>
  );
}
