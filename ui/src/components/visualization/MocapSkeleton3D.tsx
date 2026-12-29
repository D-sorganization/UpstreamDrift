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

export interface MarkerTrail {
  name: string;
  points: readonly (readonly number[])[];
  color?: string;
}

interface MocapSkeleton3DProps {
  joints: MocapJoint[];
  edges?: Edge[];
  fit?: Focus | null;
  showGrid?: boolean;
  focusedMarkers?: readonly string[];
  extraLinks?: readonly (readonly [string, string])[];
  trails?: readonly MarkerTrail[];
}

/** Normalize a joint position into a 3-tuple (missing z treated as 0). */
function toVec3(position: readonly number[]): [number, number, number] {
  return [position[0] ?? 0, position[1] ?? 0, position[2] ?? 0];
}

/** Use prefiltered edges from the marker stage or the source parent graph. */
export function MocapSkeletonJoints({
  joints,
  edges,
  fit,
  focusedMarkers = [],
  extraLinks = [],
  trails = [],
}: MocapSkeleton3DProps) {
  const { points, edges: bones } = edges
    ? { points: joints, edges }
    : scene(joints, 'xy', 0, false);
  const size = fit ? 0.024 * fit.radius : 0.04;
  const focused = new Set(focusedMarkers);
  const byName = new Map(points.map((joint) => [joint.name, joint]));
  const links = extraLinks.flatMap(([a, b]) => {
    const start = byName.get(a);
    const end = byName.get(b);
    return start && end
      ? [{ name: `${a}-${b}`, start: toVec3(start.position), end: toVec3(end.position) }]
      : [];
  });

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

      {links.map((link) => (
        <Line
          key={`link-${link.name}`}
          points={[link.start, link.end]}
          color="#f59e0b"
          lineWidth={3}
        />
      ))}
      {trails
        .filter((trail) => trail.points.length > 1)
        .map((trail) => (
          <Line
            key={`trail-${trail.name}`}
            points={trail.points.map((point) => toVec3(point))}
            color={trail.color ?? '#f59e0b'}
            lineWidth={2}
            transparent
            opacity={0.85}
          />
        ))}

      {/* Joints: spheres sized and faded by confidence; focused markers enlarged */}
      {points.map((joint) => {
        const isFocused = focused.has(joint.name);
        const color = isFocused ? '#fbbf24' : (joint.color ?? '#60a5fa');
        return (
          <mesh
            key={`joint-${joint.name}`}
            position={toVec3(joint.position)}
            name={joint.name}
          >
            <sphereGeometry
              args={[size * (0.5 + joint.confidence * 0.5) * (isFocused ? 1.8 : 1), 12, 12]}
            />
            <meshStandardMaterial
              color={color}
              emissive={color}
              emissiveIntensity={0.26}
              transparent
              opacity={
                (0.4 + joint.confidence * 0.6) *
                (focused.size > 0 && !isFocused ? 0.45 : 1)
              }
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
export function MocapSkeleton3D({
  joints,
  edges,
  fit,
  showGrid = true,
  focusedMarkers,
  extraLinks,
  trails,
}: MocapSkeleton3DProps) {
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

        {showGrid && (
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
        )}

        <MocapSkeletonJoints
          joints={joints}
          edges={edges}
          fit={fit}
          focusedMarkers={focusedMarkers}
          extraLinks={extraLinks}
          trails={trails}
        />

        {!fit && <axesHelper args={[0.5]} />}
      </Canvas>
    </div>
  );
}

// Default export so route modules can `React.lazy(() => import(...))` it
// without a named-to-default mapping step.
export default MocapSkeleton3D;
