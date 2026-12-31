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
import { scene, type Edge, type Focus } from '@/components/markers/scene';
import { appearance, DEFAULT_MARKERS, type Appearance } from './markerStyle';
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
  look?: Appearance;
  showGrid?: boolean;
  focusedMarkers?: readonly string[];
  extraLinks?: readonly (readonly [string, string])[];
  trails?: readonly MarkerTrail[];
  sweep?: Sweep & { fill: boolean; grid: boolean };
}

/** Normalize a joint position into a 3-tuple (missing z treated as 0). */
function toVec3(position: readonly number[]): [number, number, number] {
  return [position[0] ?? 0, position[1] ?? 0, position[2] ?? 0];
}

const standard = appearance([], DEFAULT_MARKERS);

/** Use prefiltered edges from the marker stage or the source parent graph. */
export function MocapSkeletonJoints({
  joints,
  edges,
  fit,
  look = standard,
  focusedMarkers = [],
  extraLinks = [],
  trails = [],
}: MocapSkeleton3DProps) {
  const { points, edges: bones } = edges
    ? { points: joints, edges }
    : scene(joints, 'xy', 0, false);
  // Appearance radii are relative to the unfitted scene.
  const unit = fit ? 0.6 * fit.radius : 1;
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
      {bones.map((bone, i) => {
        const style = look.link(bone.child, bone.confidence, bone.color);
        return (
          <Line
            key={i}
            points={[bone.start, bone.end]}
            color={style.color}
            lineWidth={style.width}
            transparent
            depthWrite={style.depthWrite}
            opacity={style.opacity}
          />
        );
      })}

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

      {/* Change the mesh scale without replacing its geometry. */}
      {points.map((joint) => {
        const style = look.marker(joint.name, joint.confidence, joint.color);
        const isFocused = focused.has(joint.name);
        const color = isFocused ? '#fbbf24' : style.color;
        return (
          <mesh
            key={`joint-${joint.name}`}
            position={toVec3(joint.position)}
            scale={unit * style.radius * (isFocused ? 1.8 : 1)}
            name={joint.name}
          >
            <sphereGeometry args={[1, 12, 12]} />
            <meshStandardMaterial
              color={color}
              emissive={color}
              emissiveIntensity={0.26}
              transparent
              depthWrite={style.depthWrite}
              opacity={style.opacity * (focused.size > 0 && !isFocused ? 0.45 : 1)}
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
  look = standard,
  showGrid = true,
  focusedMarkers,
  extraLinks,
  trails,
  sweep,
}: MocapSkeleton3DProps) {
  const [x, y, z] = fit?.center ?? [0, 0, 0];
  const r = fit?.radius ?? 1;
  const gridVisible = showGrid && look.grid && (!sweep || sweep.grid);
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

        {gridVisible && (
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
          look={look}
          focusedMarkers={focusedMarkers}
          extraLinks={extraLinks}
          trails={trails}
        />

        {sweep && <RibbonScene sweep={sweep} fill={sweep.fill} />}

        {gridVisible && !fit && <axesHelper args={[0.5]} />}
      </Canvas>
    </div>
  );
}

// Default export so route modules can `React.lazy(() => import(...))` it
// without a named-to-default mapping step.
export default MocapSkeleton3D;
