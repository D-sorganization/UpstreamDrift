/**
 * MocapSkeleton3D - R3F 3D visualization of a motion-capture skeleton frame.
 *
 * Renders joints as spheres and bones (parent-child connections) as line
 * segments inside an orbitable Canvas with a ground grid. Consumes the same
 * frame data shape (`JointData[]`) as the 2D SVG `SkeletonRenderer` in
 * `ui/src/pages/MotionCapture.tsx`, so the two views are interchangeable.
 *
 * Kept in its own module so route pages can lazy-load it and three.js stays
 * out of the initial chunk (same pattern as Scene3D).
 *
 * See issue #8406.
 */

import { RibbonScene } from '../viewers/ribbon/RibbonScene';
import type { Sweep } from '../viewers/ribbon/range';
import { appearance, DEFAULT_MARKERS, type Appearance } from './markerStyle';
import { useMemo } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Grid, Line } from '@react-three/drei';
import { useReplayOrbit } from '@/components/viewers/camera/viewpoint';

/**
 * Joint data consumed by the 3D skeleton. Structurally identical to
 * `JointData` in `ui/src/pages/MotionCapture.tsx` (declared here too so the
 * page can lazy-load this module without a value-level circular import).
 */
export interface MocapJoint {
  name: string;
  /** [x, y, z] position; z may be omitted for 2D sources. */
  position: number[];
  /** Detection confidence in [0, 1]. */
  confidence: number;
  parent: string | null;
}

interface MocapSkeleton3DProps {
  joints: MocapJoint[];
  sweep?: Sweep & { fill: boolean };
  look?: Appearance;
}

const standard = appearance([], DEFAULT_MARKERS);

/** Normalize a joint position into a 3-tuple (missing z treated as 0). */
function toVec3(position: number[]): [number, number, number] {
  return [position[0] ?? 0, position[1] ?? 0, position[2] ?? 0];
}

interface BoneSegment {
  name: string;
  start: [number, number, number];
  end: [number, number, number];
  confidence: number;
}

/**
 * Joints + bones as three.js objects. Split from the Canvas wrapper so it can
 * be reused inside an existing scene if ever needed.
 */
export function MocapSkeletonJoints({ joints, look = standard }: MocapSkeleton3DProps) {
  const bones = useMemo<BoneSegment[]>(() => {
    const jointMap = new Map<string, MocapJoint>();
    for (const joint of joints) {
      jointMap.set(joint.name, joint);
    }
    const segments: BoneSegment[] = [];
    for (const joint of joints) {
      if (!joint.parent) continue;
      const parent = jointMap.get(joint.parent);
      if (!parent) continue;
      segments.push({
        name: joint.name,
        start: toVec3(parent.position),
        end: toVec3(joint.position),
        confidence: Math.min(joint.confidence, parent.confidence),
      });
    }
    return segments;
  }, [joints]);

  return (
    <group>
      {/* Bones: parent → child segments, opacity scaled by confidence */}
      {bones.map((bone) => {
        const style = look.link(bone.name, bone.confidence);
        return (
          <Line
            key={`bone-${bone.name}`}
            points={[bone.start, bone.end]}
            color={style.color}
            lineWidth={style.width}
            transparent
            depthWrite={style.depthWrite}
            opacity={style.opacity}
          />
        );
      })}

      {/* Change the mesh scale without replacing its geometry. */}
      {joints.map((joint) => {
        const style = look.marker(joint.name, joint.confidence);
        return (
          <mesh
            key={`joint-${joint.name}`}
            position={toVec3(joint.position)}
            scale={style.radius}
            name={joint.name}
          >
            <sphereGeometry args={[1, 12, 12]} />
            <meshStandardMaterial
              color={style.color}
              transparent
              depthWrite={style.depthWrite}
              opacity={style.opacity}
            />
          </mesh>
        );
      })}
    </group>
  );
}

/**
 * Full 3D skeleton view: Canvas + lights + orbit controls + grid + skeleton.
 */
export function MocapSkeleton3D({ joints, sweep, look = standard }: MocapSkeleton3DProps) {
  return (
    <div
      role="img"
      aria-label="3D motion-capture skeleton. Use mouse to rotate view, scroll to zoom."
      className="w-full h-full"
      data-testid="mocap-skeleton-3d"
    >
      <Canvas
        camera={{ position: [1.6, 1.2, 1.6], fov: 50 }}
        className="bg-gray-900 w-full h-full"
        frameloop={useReplayOrbit() ? 'demand' : 'always'}
      >
        <ambientLight intensity={0.6} />
        <directionalLight position={[5, 5, 5]} intensity={0.8} />

        <OrbitControls
          ref={useReplayOrbit()}
          enableDamping
          dampingFactor={0.05}
          minDistance={0.5}
          maxDistance={10}
        />

        {look.grid && <Grid
          infiniteGrid
          cellSize={0.25}
          cellThickness={0.5}
          sectionSize={1}
          sectionThickness={1}
          fadeDistance={20}
        />}

        {sweep && <RibbonScene sweep={sweep} fill={sweep.fill} />}
        <MocapSkeletonJoints joints={joints} look={look} />

        {look.grid && <axesHelper args={[0.5]} />}
      </Canvas>
    </div>
  );
}

// Default export so route modules can `React.lazy(() => import(...))` it
// without a named-to-default mapping step.
export default MocapSkeleton3D;
