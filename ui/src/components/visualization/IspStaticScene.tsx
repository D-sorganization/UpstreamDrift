/** Static Three.js ISP views (disc, wedge sector arc, Kwon FSP quad) for isp_scene.v1. */
import { useEffect, useMemo, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { Grid, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { zUpToThreeYUp } from '@/types/ispScene';
import type { FspOverlayV1, IspSceneFrameV1, IspSceneV1 } from '@/types/ispScene';

export type IspStaticViewMode = 'disc' | 'wedge' | 'fsp' | 'disc+fsp';
export interface IspDiscGeometryOptions { radiusM?: number; segments?: number; }
export interface IspWedgeArcGeometryOptions { radiusM?: number; halfAngleDeg?: number; segments?: number; }
export interface FspQuadGeometryOptions { halfWidthM?: number; halfHeightM?: number; }
export interface IspStaticSceneProps {
  scene: IspSceneV1;
  frameIndex?: number;
  mode?: IspStaticViewMode;
  onModeChange?: (mode: IspStaticViewMode) => void;
  discOptions?: IspDiscGeometryOptions;
  wedgeOptions?: IspWedgeArcGeometryOptions;
  fspOptions?: FspQuadGeometryOptions;
}

const VIEW_MODES: ReadonlyArray<{ id: IspStaticViewMode; label: string }> = [
  { id: 'disc', label: 'Disc' }, { id: 'wedge', label: 'Wedge' },
  { id: 'fsp', label: 'FSP' }, { id: 'disc+fsp', label: 'Disc + FSP' },
];

function unitAxis(vec: readonly [number, number, number], label: string): THREE.Vector3 {
  const v = zUpToThreeYUp(vec);
  const len = v.length();
  if (!Number.isFinite(len) || len <= 1e-9) throw new Error(`${label} must be finite and non-zero`);
  return v.divideScalar(len);
}

function finalizeGeometry(positions: Float32Array, indices: number[]): THREE.BufferGeometry {
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  return geom;
}

function buildFan(frame: IspSceneFrameV1, radiusM: number, angles: readonly number[], closed: boolean): THREE.BufferGeometry {
  if (!frame.valid) throw new Error('Cannot build ISP geometry from an invalid frame');
  if (!Number.isFinite(radiusM) || radiusM <= 0) throw new Error('radiusM must be finite and > 0');
  const hub = zUpToThreeYUp(frame.hub_m);
  const s = unitAxis(frame.shaft_s, 'shaft_s');
  const t = unitAxis(frame.tangent_t, 'tangent_t');
  const n = unitAxis(frame.normal_n, 'normal_n');
  const positions = new Float32Array((1 + angles.length) * 3);
  positions.set([hub.x, hub.y, hub.z], 0);
  const pt = new THREE.Vector3();
  for (let i = 0; i < angles.length; i += 1) {
    pt.copy(hub).addScaledVector(s, radiusM * Math.cos(angles[i])).addScaledVector(t, radiusM * Math.sin(angles[i]));
    positions.set([pt.x, pt.y, pt.z], (i + 1) * 3);
  }
  const triCount = closed ? angles.length : angles.length - 1;
  const flip = new THREE.Vector3().crossVectors(s, t).dot(n) < 0;
  const indices: number[] = [];
  for (let i = 0; i < triCount; i += 1) {
    const b = i + 1;
    const c = closed ? ((i + 1) % triCount) + 1 : i + 2;
    indices.push(0, flip ? c : b, flip ? b : c);
  }
  return finalizeGeometry(positions, indices);
}

/** Translucent ISP disc in the `(shaft_s, tangent_t)` plane centered at `hub_m`. */
// eslint-disable-next-line react-refresh/only-export-components
export function buildIspDiscGeometry(frame: IspSceneFrameV1, { radiusM = 0.8, segments = 32 }: IspDiscGeometryOptions = {}): THREE.BufferGeometry {
  if (!Number.isInteger(segments) || segments < 3) throw new Error('segments must be an integer >= 3');
  return buildFan(frame, radiusM, Array.from({ length: segments }, (_, i) => (2 * Math.PI * i) / segments), true);
}

/** ISP pie/wedge sector arc along `shaft_s` sweeping across `tangent_t` at `hub_m`. */
// eslint-disable-next-line react-refresh/only-export-components
export function buildIspWedgeArcGeometry(frame: IspSceneFrameV1, { radiusM = 0.8, halfAngleDeg = 35, segments = 16 }: IspWedgeArcGeometryOptions = {}): THREE.BufferGeometry {
  if (!Number.isFinite(halfAngleDeg) || halfAngleDeg <= 0 || halfAngleDeg > 180) throw new Error('halfAngleDeg must be in (0, 180]');
  if (!Number.isInteger(segments) || segments < 1) throw new Error('segments must be an integer >= 1');
  const hr = (halfAngleDeg * Math.PI) / 180;
  return buildFan(frame, radiusM, Array.from({ length: segments + 1 }, (_, i) => -hr + (2 * hr * i) / segments), false);
}

/** Kwon FSP quad overlay in `(in_plane_x, in_plane_y)` around `origin_m`. */
// eslint-disable-next-line react-refresh/only-export-components
export function buildFspQuadGeometry(fsp: FspOverlayV1, { halfWidthM = 1.5, halfHeightM = 1.5 }: FspQuadGeometryOptions = {}): THREE.BufferGeometry {
  if (!Number.isFinite(halfWidthM) || halfWidthM <= 0 || !Number.isFinite(halfHeightM) || halfHeightM <= 0) {
    throw new Error('halfWidthM and halfHeightM must be > 0');
  }
  const origin = zUpToThreeYUp(fsp.origin_m);
  const xAxis = unitAxis(fsp.in_plane_x, 'fsp.in_plane_x');
  const yAxis = unitAxis(fsp.in_plane_y, 'fsp.in_plane_y');
  const normal = unitAxis(fsp.normal_n, 'fsp.normal_n');
  const corners = [[-halfWidthM, -halfHeightM], [halfWidthM, -halfHeightM], [halfWidthM, halfHeightM], [-halfWidthM, halfHeightM]] as const;
  const positions = new Float32Array(12);
  const pt = new THREE.Vector3();
  corners.forEach(([u, v], i) => {
    pt.copy(origin).addScaledVector(xAxis, u).addScaledVector(yAxis, v);
    positions.set([pt.x, pt.y, pt.z], i * 3);
  });
  const flip = new THREE.Vector3().crossVectors(xAxis, yAxis).dot(normal) < 0;
  return finalizeGeometry(positions, flip ? [0, 2, 1, 0, 3, 2] : [0, 1, 2, 0, 2, 3]);
}

export function IspStaticScene({
  scene, frameIndex = 0, mode, onModeChange, discOptions, wedgeOptions, fspOptions,
}: IspStaticSceneProps) {
  const [internalMode, setInternalMode] = useState<IspStaticViewMode>('disc');
  const activeMode = mode ?? internalMode;
  const idx = scene.frames.length > 0 ? Math.max(0, Math.min(frameIndex, scene.frames.length - 1)) : -1;
  const activeFrame = idx >= 0 ? scene.frames[idx] : null;
  const showDisc = activeMode === 'disc' || activeMode === 'disc+fsp';
  const showWedge = activeMode === 'wedge';
  const showFsp = activeMode === 'fsp' || activeMode === 'disc+fsp';

  const discGeometry = useMemo(() => (showDisc && activeFrame?.valid ? buildIspDiscGeometry(activeFrame, discOptions) : null), [showDisc, activeFrame, discOptions]);
  const wedgeGeometry = useMemo(() => (showWedge && activeFrame?.valid ? buildIspWedgeArcGeometry(activeFrame, wedgeOptions) : null), [showWedge, activeFrame, wedgeOptions]);
  const fspGeometry = useMemo(() => (showFsp && scene.fsp ? buildFspQuadGeometry(scene.fsp, fspOptions) : null), [showFsp, scene.fsp, fspOptions]);
  useEffect(() => () => discGeometry?.dispose(), [discGeometry]);
  useEffect(() => () => wedgeGeometry?.dispose(), [wedgeGeometry]);
  useEffect(() => () => fspGeometry?.dispose(), [fspGeometry]);

  const selectMode = (next: IspStaticViewMode) => {
    if (mode === undefined) setInternalMode(next);
    onModeChange?.(next);
  };

  return (
    <div className="relative w-full h-full flex flex-col bg-canvas text-token-text" data-testid="isp-static-scene">
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 bg-surface/90 border-b border-token-border">
        <div role="radiogroup" aria-label="ISP view mode" className="flex items-center gap-1">
          {VIEW_MODES.map((item) => (
            <button
              key={item.id} type="button" role="radio" aria-checked={activeMode === item.id} onClick={() => selectMode(item.id)}
              className={`px-2.5 py-1 text-xs rounded transition-colors ${activeMode === item.id ? 'bg-primary text-white font-semibold' : 'text-token-muted hover:text-token-text hover:bg-surface-raised'}`}
            >
              {item.label}
            </button>
          ))}
        </div>
        <div className="text-xs text-token-muted">
          {!activeFrame ? 'No frames available' : activeFrame.valid ? `t = ${activeFrame.t_s.toFixed(3)} s` : `Invalid / degenerate frame (${activeFrame.degeneracy_flags.join(', ') || 'unavailable'})`}
        </div>
      </div>
      <div role="img" aria-label="3D Instantaneous Swing Plane static visualization" className="relative flex-1 min-h-[240px]">
        <Canvas camera={{ position: [2.2, 1.8, 2.2], fov: 45 }} className="w-full h-full">
          <ambientLight intensity={0.6} />
          <directionalLight position={[5, 8, 5]} intensity={0.9} />
          <OrbitControls enableDamping dampingFactor={0.05} />
          <Grid infiniteGrid cellSize={0.5} sectionSize={2} fadeDistance={20} />
          {discGeometry && (
            <mesh name="isp-disc-mesh" geometry={discGeometry}>
              <meshStandardMaterial color="#38bdf8" transparent opacity={0.35} side={THREE.DoubleSide} depthWrite={false} />
            </mesh>
          )}
          {wedgeGeometry && (
            <mesh name="isp-wedge-mesh" geometry={wedgeGeometry}>
              <meshStandardMaterial color="#f59e0b" transparent opacity={0.45} side={THREE.DoubleSide} depthWrite={false} />
            </mesh>
          )}
          {fspGeometry && (
            <mesh name="fsp-quad-mesh" geometry={fspGeometry}>
              <meshStandardMaterial color="#22c55e" transparent opacity={0.28} side={THREE.DoubleSide} depthWrite={false} />
            </mesh>
          )}
        </Canvas>
      </div>
    </div>
  );
}
