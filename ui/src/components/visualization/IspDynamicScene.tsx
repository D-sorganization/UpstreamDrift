import { useEffect, useMemo } from 'react';
import { Canvas } from '@react-three/fiber';
import { Line, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import {
  DEFAULT_MAX_GAP_S,
  alignPlusYTo,
  buildDynamicRibbonSegments,
  buildMacKenzieArrowSpecs,
  formatIspReadout,
  isFiniteVec3,
  vec3ToThreeYUp,
  type IspDynamicSceneData,
  type MacKenzieArrowSpec,
} from './ispDynamicGeometry';

export interface IspDynamicSceneProps {
  scene: IspDynamicSceneData | null | undefined;
  frameIndex: number;
  maxGapS?: number;
  halfWidthM?: number;
  scaleMPerN?: number;
  maxArrowLengthM?: number;
  className?: string;
}

function MacKenzieArrowMesh({ arrow }: { arrow: MacKenzieArrowSpec }) {
  const quat = useMemo(() => alignPlusYTo(arrow.direction), [arrow.direction]);
  const headLen = Math.min(0.08, arrow.lengthM * 0.3);
  const shaftLen = Math.max(0, arrow.lengthM - headLen);
  const shaftMid = useMemo(() => arrow.anchor.clone().addScaledVector(arrow.direction, shaftLen * 0.5), [arrow.anchor, arrow.direction, shaftLen]);
  const headMid = useMemo(() => arrow.anchor.clone().addScaledVector(arrow.direction, shaftLen + headLen * 0.5), [arrow.anchor, arrow.direction, shaftLen, headLen]);

  return (
    <group name={`mackenzie-arrow-${arrow.component}`} data-isp-arrow={arrow.component} data-arrow-state={arrow.state}>
      {arrow.state === 'active' && arrow.lengthM > 1e-6 && (
        <>
          {shaftLen > 1e-6 && (
            <mesh position={[shaftMid.x, shaftMid.y, shaftMid.z]} quaternion={quat}>
              <cylinderGeometry args={[0.01, 0.01, shaftLen, 12]} />
              <meshStandardMaterial color={arrow.color} />
            </mesh>
          )}
          <mesh position={[headMid.x, headMid.y, headMid.z]} quaternion={quat}>
            <coneGeometry args={[0.024, headLen, 12]} />
            <meshStandardMaterial color={arrow.color} />
          </mesh>
        </>
      )}
    </group>
  );
}

export function IspDynamicOverlay({ scene, frameIndex, maxGapS = DEFAULT_MAX_GAP_S, halfWidthM, scaleMPerN, maxArrowLengthM }: IspDynamicSceneProps) {
  const frames = useMemo(() => scene?.frames ?? [], [scene]);
  const activeFrame = frameIndex >= 0 && frameIndex < frames.length ? frames[frameIndex] : null;
  const segments = useMemo(() => buildDynamicRibbonSegments(frames, { maxGapS, halfWidthM }), [frames, maxGapS, halfWidthM]);

  useEffect(() => () => {
    for (const seg of segments) seg.geometry.dispose();
  }, [segments]);

  const arrows = useMemo(() => buildMacKenzieArrowSpecs(activeFrame, { scaleMPerN, maxLengthM: maxArrowLengthM }), [activeFrame, scaleMPerN, maxArrowLengthM]);
  const shaftPoints = useMemo<[number, number, number][] | null>(() => {
    if (!activeFrame || !isFiniteVec3(activeFrame.hub_m) || !isFiniteVec3(activeFrame.head_m)) return null;
    const hub = vec3ToThreeYUp(activeFrame.hub_m);
    const head = vec3ToThreeYUp(activeFrame.head_m);
    return [[hub.x, hub.y, hub.z], [head.x, head.y, head.z]];
  }, [activeFrame]);

  return (
    <group name="isp-dynamic-overlay">
      {segments.map((seg, idx) => (
        <mesh key={`ribbon-${seg.frameIndices[0]}-${seg.frameIndices[seg.frameIndices.length - 1]}`} name={`isp-ribbon-segment-${idx}`} data-isp-ribbon-segment={idx} geometry={seg.geometry}>
          <meshStandardMaterial color="#38bdf8" side={THREE.DoubleSide} transparent opacity={0.65} />
        </mesh>
      ))}
      {shaftPoints && <Line points={shaftPoints} color="#e2e8f0" lineWidth={3} />}
      {arrows.map((arrow) => <MacKenzieArrowMesh key={arrow.component} arrow={arrow} />)}
    </group>
  );
}

export function IspDynamicScene(props: IspDynamicSceneProps) {
  const { scene, frameIndex, maxGapS = DEFAULT_MAX_GAP_S, className = '' } = props;
  const frames = scene?.frames ?? [];
  const activeFrame = frameIndex >= 0 && frameIndex < frames.length ? frames[frameIndex] : null;
  const prevFrame = frameIndex > 0 && frameIndex < frames.length ? frames[frameIndex - 1] : null;
  const readout = useMemo(() => formatIspReadout(activeFrame, maxGapS, prevFrame), [activeFrame, maxGapS, prevFrame]);

  return (
    <div data-testid="isp-dynamic-scene" className={`relative w-full h-full min-h-[320px] bg-canvas rounded-lg overflow-hidden ${className}`}>
      <Canvas camera={{ position: [1.5, 1.4, 1.8], fov: 45 }}>
        <ambientLight intensity={0.6} />
        <directionalLight position={[2, 4, 3]} intensity={0.9} />
        <OrbitControls makeDefault />
        <IspDynamicOverlay {...props} />
      </Canvas>
      <aside data-testid="isp-readout-panel" className="absolute top-3 right-3 bg-surface/90 border border-token-border rounded-md p-3 text-xs text-token-text space-y-1.5 backdrop-blur-sm min-w-[180px]">
        <div className="flex items-center justify-between gap-2">
          <span className="font-semibold text-token-muted">ISP Readout</span>
          <span data-testid="isp-status-badge" className={`px-1.5 py-0.5 rounded font-mono text-[11px] ${readout.status === 'valid' ? 'bg-emerald-500/20 text-emerald-300' : 'bg-amber-500/20 text-amber-300'}`}>
            {readout.status}
          </span>
        </div>
        <dl className="grid grid-cols-2 gap-x-3 gap-y-0.5 font-mono">
          <dt className="text-token-subtle">t (s)</dt><dd className="text-right">{readout.t_s}</dd>
          <dt className="text-sky-400">F_s (N)</dt><dd className="text-right">{readout.f_s}</dd>
          <dt className="text-emerald-400">F_t (N)</dt><dd className="text-right">{readout.f_t}</dd>
          <dt className="text-orange-400">F_n (N)</dt><dd className="text-right">{readout.f_n}</dd>
          <dt className="text-token-subtle">Elev (deg)</dt><dd className="text-right">{readout.elevation_deg}</dd>
          <dt className="text-token-subtle">|ω| (rad/s)</dt><dd className="text-right">{readout.omega_norm}</dd>
          <dt className="text-token-subtle">Inc (deg/s)</dt><dd className="text-right">{readout.inclination_rate_deg_s}</dd>
        </dl>
        {readout.degeneracyFlags.length > 0 && (
          <div className="text-[11px] text-amber-300 font-mono truncate">flags: {readout.degeneracyFlags.join(', ')}</div>
        )}
      </aside>
    </div>
  );
}
