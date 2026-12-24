import { useEffect, useMemo, useRef, type RefObject } from 'react';
import { Environment } from '@react-three/drei';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';

import { Surface } from '@/avatar/Surface';
import { logger } from '@/utils/logger';
import { daylight, skyMap, contactOpacity, type LightingPreset } from './daylight';
export type { LightingPreset } from './daylight';

function contactMap() {
  const bytes = new Uint8Array(64 * 64 * 4);
  for (let i = 0; i < 4096; i++) {
    const r = Math.hypot(i % 64 - 31.5, Math.floor(i / 64) - 31.5);
    bytes[i * 4 + 3] = 255 * Math.exp(-0.005 * r * r);
  }
  const map = new THREE.DataTexture(bytes, 64, 64);
  map.magFilter = map.minFilter = THREE.LinearFilter;
  map.needsUpdate = true;
  return map;
}

type Subject = RefObject<THREE.Group | null>;
const anchors = [
  /(?:left.*(?:shoe|foot|cleat|leg$)|(?:foot|shoe|cleat)_l$)/i,
  /(?:right.*(?:shoe|foot|cleat|leg$)|(?:foot|shoe|cleat)_r$)/i,
  /^(?:golf_)?ball$/i,
];
const anchorLabels = ['left foot', 'right foot', 'ball'];
/** Frames an anchor may stay unmatched (a model still loading) before we warn. */
const MISSING_ANCHOR_GRACE_FRAMES = 120;

function Contacts({ subject }: { subject: Subject }) {
  const shadows = useRef<THREE.Group>(null);
  const map = useMemo(() => contactMap(), []);
  const box = useMemo(() => new THREE.Box3(), []);
  const missing = useRef({ labels: '', frames: 0 });
  useEffect(() => () => map.dispose(), [map]);
  useFrame(() => {
    if (!shadows.current?.isGroup) return;
    const root = subject.current?.isGroup ? subject.current : null;
    const found = new Set<number>();
    root?.traverseVisible((node) => {
      if (node instanceof THREE.Mesh) node.castShadow = node.receiveShadow = true;
      const index = anchors.findIndex(pattern => pattern.test(node.name));
      if (index < 0 || found.has(index)) return;
      node.updateWorldMatrix(true, true);
      box.setFromObject(node);
      if (box.isEmpty()) return;
      found.add(index);
      const shadow = shadows.current!.children[index] as THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
      box.getCenter(shadow.position);
      shadow.position.y = 0.002;
      shadow.material.opacity = contactOpacity(box.min.y);
    });
    shadows.current.children.forEach((mesh, i) => { mesh.visible = found.has(i); });

    // An unmatched anchor drops its shadow, so report it once per distinct gap.
    const labels = anchorLabels.filter((_, i) => !found.has(i)).join(', ');
    if (labels !== missing.current.labels) missing.current = { labels, frames: 0 };
    if (labels && ++missing.current.frames === MISSING_ANCHOR_GRACE_FRAMES) {
      logger.warn(`Lighting: no contact shadow for: ${labels}`);
    }
  });
  return (
    <group ref={shadows}>
      {anchors.map((pattern, i) => (
        <mesh key={pattern.source} rotation={[-Math.PI / 2, 0, 0]} visible={false}>
          <planeGeometry args={i === 2 ? [0.108, 0.108] : [0.34, 0.57]} />
          <meshBasicMaterial map={map} transparent depthWrite={false} />
        </mesh>
      ))}
    </group>
  );
}

export function Lighting({ preset, subject }: { preset: LightingPreset; subject: Subject }) {
  const p = daylight[preset];
  const map = useMemo(() => skyMap(preset), [preset]);
  useEffect(() => () => map.dispose(), [map]);
  useFrame(({ gl }) => {
    if (gl) gl.toneMappingExposure = p.exposure;
  });
  return (
    <>
      <Environment map={map} background environmentIntensity={p.ibl} />
      <fog attach="fog" args={[p.horizon, 5, 32]} />
      <directionalLight name={preset} position={p.sun} color={p.color} intensity={p.intensity}
        castShadow shadow-mapSize={[1024, 1024]} shadow-normalBias={0.003} shadow-bias={-0.0001}
        shadow-camera-left={-3} shadow-camera-right={3} shadow-camera-bottom={-3}
        shadow-camera-top={3} shadow-camera-near={0.1} shadow-camera-far={15} />
      <mesh receiveShadow position-y={-0.004} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[40, 64]} />
        <Surface kind="turf" />
      </mesh>
      <Contacts subject={subject} />
    </>
  );
}
