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

import { scene, type Edge, type Focus } from '@/components/markers/scene';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Grid, Line } from '@react-three/drei';
import { MIN_DISTANCE, MAX_DISTANCE } from '@/components/viewers/camera/framing';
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
  color?: string;
}

interface MocapSkeleton3DProps {
  joints: MocapJoint[];
  edges?: Edge[];
  fit?: Focus | null;
}

/** Use prefiltered edges from the marker stage or the source parent graph. */
export function MocapSkeletonJoints({ joints, edges, fit }: MocapSkeleton3DProps) {
  const { points, edges: bones } = edges
    ? { points: joints, edges }
    : scene(joints, 'xy', 0, false);
  const size = fit ? 0.024 * fit.radius : 0.04;

  return (
    <group>
      {/* Bones: parent → child segments, opacity scaled by confidence */}
      {bones.map((bone, i) => (
        <Line
          key={i}
          points={[bone.start, bone.end]}
          color={bone.color}
          lineWidth={2}
          transparent
          opacity={0.3 + bone.confidence * 0.7}
        />
      ))}

      {/* Joints: spheres sized and faded by confidence */}
      {points.map((joint) => (
        <mesh
          key={`joint-${joint.name}`}
          position={joint.position as [number, number, number]}
          name={joint.name}
        >
          <sphereGeometry args={[size * (0.5 + joint.confidence * 0.5), 12, 12]} />
          <meshStandardMaterial
            color={joint.color ?? '#60a5fa'}
            emissive={joint.color ?? '#60a5fa'}
            emissiveIntensity={0.26}
            transparent
            opacity={0.4 + joint.confidence * 0.6}
          />
        </mesh>
      ))}
    </group>
  );
}

/**
 * Full 3D skeleton view: Canvas + lights + orbit controls + grid + skeleton.
 */
export function MocapSkeleton3D({ joints, edges, fit }: MocapSkeleton3DProps) {
  const [x, y, z] = fit?.center ?? [0, 0, 0];
  const r = fit?.radius ?? 1;
  // A bounding sphere at 3 radii subtends less than the 25° half field.
  const eye: [number, number, number] = fit
    ? [x + r * 1.2, y + r * 0.6, z + r * 2.7]
    : [1.6, 1.2, 1.6];
  return (
    <div
      role="img"
      aria-label="3D motion-capture skeleton. Use mouse to rotate view, scroll to zoom."
      className="w-full h-full"
      data-testid="mocap-skeleton-3d"
    >
      <Canvas
        camera={{ position: eye, fov: 50, near: r / 100, far: 1000 * r }}
        className="bg-gray-900 w-full h-full"
        frameloop={useReplayOrbit() ? 'demand' : 'always'}
      >
        <ambientLight intensity={0.6} />
        <directionalLight position={[5, 5, 5]} intensity={0.8} />

        <OrbitControls
          ref={useReplayOrbit()}
          enableDamping
          dampingFactor={0.05}
          target={fit?.center ?? [0, 0, 0]}
          minDistance={MIN_DISTANCE * r}
          maxDistance={MAX_DISTANCE * r}
        />

        <Grid
          {...(fit
            ? { cellColor: '#24354b', sectionColor: '#3c506b', fadeDistance: 8 * r }
            : { fadeDistance: 20 })}
          infiniteGrid
          cellSize={0.25}
          cellThickness={0.5}
          sectionSize={1}
          sectionThickness={1}
        />

        <MocapSkeletonJoints joints={joints} edges={edges} fit={fit} />

        {!fit && <axesHelper args={[0.5]} />}
      </Canvas>
    </div>
  );
}

// Default export so route modules can `React.lazy(() => import(...))` it
// without a named-to-default mapping step.
export default MocapSkeleton3D;
