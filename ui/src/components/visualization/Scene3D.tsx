/**
 * Scene3D - 3D visualization of golf swing simulation.
 *
 * Renders either a URDF model (when available) or falls back to
 * hardcoded capsule/sphere geometry. Supports joint angle animation,
 * club trajectory trails, and force/torque overlays.
 *
 * See issue #1201, #1199
 */

import { lazy, Suspense, useRef, useMemo, useState, useCallback, useEffect } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Grid, TransformControls } from '@react-three/drei';
import * as THREE from 'three';
type OrbitControlsImpl = React.ComponentRef<typeof OrbitControls>;
import type { SimulationFrame } from '@/api/client';
import { URDFViewer } from './URDFViewer';
import type { URDFModel } from './URDFViewer';
import { GolferModel, ClubTrajectory } from './GolferModel';
import { ForceOverlay as ForceOverlayComponent } from './ForceOverlay';
import { ForceLegend } from './ForceLegend';
import type { GlyphSetV1 } from '@/types/glyphs';
import { ForceColorControls } from './ForceColorControls';
import { ForceColorLayer } from './ForceColorLayer';
import { Lighting, type LightingPreset } from '@/scene/Lighting';
import { defaultForceColorScale } from './forceColors';
import { segmentForcesAtTime } from './segmentForceFrame';
import type { SegmentForceFrame } from './segmentForceFrame';

import type { ReplayView } from '@/avatar/Golfer';
import { replayFollowPosition } from '@/avatar/retarget';

const ReplayGolfer = lazy(() => import('@/avatar/Golfer').then(m => ({ default: m.Golfer })));

interface Props {
  replay?: ReplayView;
  /** Qualified signed axial loads synchronized to frame.time; absent means unavailable. */
  segmentLoads?: SegmentForceFrame;
  engine: string;
  frame: SimulationFrame | null;
  frames?: SimulationFrame[];
  /** Optional URDF model to render instead of hardcoded geometry. See issue #1201 */
  urdfModel?: URDFModel | null;
  /** Whether to show joint axes on the URDF model */
  showJointAxes?: boolean;
  /** Serialized GlyphSet for real force/torque visualization (ADR-0052, #11308) */
  glyphs?: GlyphSetV1 | null;
  /** Callback when gizmo is dragged to send position/rotation changes */
  onGizmoDrag?: (bodyName: string, position: number[], rotation: number[]) => void;
  /**
   * External camera preset command (#7452). The `seq` counter lets the same
   * preset be re-applied; follow_* presets enable follow mode, the static
   * presets (side/front/top) reposition the orbit camera.
   */
  cameraCommand?: CameraCommand | null;
}

/** External camera preset request. See issue #7452. */
export interface CameraCommand {
  preset: string;
  /** Monotonic counter so repeat clicks of the same preset re-apply. */
  seq: number;
}

/**
 * CameraController updates OrbitControls target to follow the golfer's root position in Follow Mode.
 */
function CameraController({
  followMode,
  rootRef,
  orbitRef,
  replay,
  replayTrack,
}: {
  replay?: ReplayView;
  replayTrack: string;
  followMode: boolean;
  rootRef: React.RefObject<THREE.Group | null>;
  orbitRef: React.RefObject<OrbitControlsImpl | null>;
}) {
  useFrame(() => {
    if (!followMode || !orbitRef.current) return;
    // Replay poses nodes below a static root, so follow the recorded track.
    // Guard partially-initialized (or test-mocked) refs (#7452)
    if (!replay && typeof rootRef.current?.getWorldPosition !== 'function') return;

    const controls = orbitRef.current;
    if (!controls.object || !controls.target) return;
    const worldPosition = replay
      ? replayFollowPosition(replay.recording, replay.seconds, replayTrack)
      : rootRef.current!.getWorldPosition(new THREE.Vector3());

    // Shift camera by the target translation delta to track target smoothly
    const targetDelta = worldPosition.clone().sub(controls.target);
    controls.object.position.add(targetDelta);

    controls.target.copy(worldPosition);
    controls.update();
  });

  return null;
}

export function Scene3D({
  replay,
  segmentLoads,
  engine: _engine, // eslint-disable-line @typescript-eslint/no-unused-vars
  frame,
  frames,
  urdfModel,
  showJointAxes = false,
  glyphs,
  onGizmoDrag,
  cameraCommand,
}: Props) {
  const orbitRef = useRef<OrbitControlsImpl | null>(null);
  const rootRef = useRef<THREE.Group>(null);
  const [forceScale, setForceScale] = useState(defaultForceColorScale);
  const segmentForces = segmentForcesAtTime(segmentLoads ?? frame?.segment_loads, frame?.time ?? NaN);
  const segmentIds = urdfModel?.links.length ? urdfModel.links.map(link => link.link_name) : [
    'torso', 'head', 'left_arm', 'right_arm', 'club_shaft', 'club_head', 'left_leg', 'right_leg',
  ];

  const [lighting, setLighting] = useState<LightingPreset>('crisp-morning');

  // Interaction State
  const [selectedBodyName, setSelectedBodyName] = useState<string | null>(null);
  const [selectedObject, setSelectedObject] = useState<THREE.Object3D | null>(null);
  const [transformMode, setTransformMode] = useState<'translate' | 'rotate'>('translate');
  const [followMode, setFollowMode] = useState<boolean>(false);
  const [followTrack, setFollowTrack] = useState('body.pelvis');

  // Handle camera presets
  const handleCameraPreset = useCallback((preset: 'front' | 'side' | 'top') => {
    setFollowMode(false);
    const controls = orbitRef.current;
    // Guard the full OrbitControls surface so a partially-initialized (or
    // test-mocked) controls instance cannot throw.
    if (!controls?.object || !controls.target) return;

    const camera = controls.object;
    const target = new THREE.Vector3(0, 1.0, 0);

    controls.target.copy(target);

    if (preset === 'front') {
      camera.position.set(0, 1.2, 3);
      camera.up.set(0, 1, 0);
    } else if (preset === 'side') {
      camera.position.set(3, 1.2, 0);
      camera.up.set(0, 1, 0);
    } else if (preset === 'top') {
      camera.position.set(0, 4, 0);
      camera.up.set(0, 0, -1);
    }

    controls.update();
  }, []);

  // Apply external camera preset commands from SimulationControls (#7452).
  // follow_ball/follow_club map onto the existing follow mode (the camera
  // tracks the model root); side/front/top reposition the orbit camera.
  useEffect(() => {
    if (!cameraCommand) return;
    // Deferred a microtask so setState is not called synchronously in the
    // effect body (react-hooks/set-state-in-effect) — same pattern as
    // useEngineCapabilities.
    let cancelled = false;
    void Promise.resolve().then(() => {
      if (cancelled) return;
      const { preset } = cameraCommand;
      if (preset === 'front' || preset === 'side' || preset === 'top') {
        handleCameraPreset(preset);
      } else if (preset.startsWith('follow')) {
        setFollowTrack(preset.replace('follow_', ''));
        setFollowMode(true);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [cameraCommand, handleCameraPreset]);

  const handleGizmoChange = () => {
    if (!selectedObject || !onGizmoDrag) return;
    const position = selectedObject.position.toArray();
    const rotation = selectedObject.rotation.toArray().slice(0, 3) as [number, number, number];
    onGizmoDrag(selectedBodyName || selectedObject.name || 'unknown', position, rotation);
  };

  // Determine whether to use URDF model or fallback
  const useURDF = urdfModel != null && urdfModel.links.length > 0;

  // Build joint angles from frame for URDF model
  const urdfJointAngles = useMemo(() => {
    if (!frame?.analysis?.joint_angles) return undefined;
    return frame.analysis.joint_angles;
  }, [frame]);

  return (
    <div
      role="img"
      aria-label="3D golf swing simulation visualization. Use mouse to rotate view, scroll to zoom."
      tabIndex={0}
      className="relative w-full h-full focus:outline-none focus:ring-2 focus:ring-blue-400"
    >
      <Canvas
        frameloop={frame || replay ? "always" : "demand"}
        shadows="percentage"
        gl={{ toneMapping: THREE.ACESFilmicToneMapping }}
        camera={{ position: [1.3, 1.45, 2.65], fov: 51 }}
        className="bg-gray-900 w-full h-full"
        dpr={replay ? 1 : undefined}
        onClick={() => {
          // Deselect on clicking empty background
          if (selectedObject) {
            setSelectedObject(null);
            setSelectedBodyName(null);
          }
        }}
      >


        <OrbitControls
          ref={orbitRef}
          target={[0, 0.76, 0]}
          enableDamping
          dampingFactor={0.05}
          minDistance={1}
          maxDistance={10}
        />

        <CameraController
          followMode={followMode}
          rootRef={rootRef}
          orbitRef={orbitRef}
          replay={replay}
          replayTrack={followTrack}
        />

        <Grid
          infiniteGrid
          cellSize={0.5}
          cellThickness={0.5}
          sectionSize={2}
          sectionThickness={1}
          cellColor="#748866"
          sectionColor="#506945"
          fadeDistance={6}
        />

        {/* Selected Link Gizmo Controls */}
        {!replay && selectedObject && (
          <TransformControls
            object={selectedObject}
            mode={transformMode}
            onObjectChange={handleGizmoChange}
          />
        )}

        {/* See issue #1201: Use URDF model when available, fallback to capsule geometry */}
        <group
          onClick={(e) => {
            if (replay) return;
            e.stopPropagation();
            let current: THREE.Object3D | null = e.object;
            while (current && current.parent) {
              if (current.name) {
                setSelectedObject(current);
                setSelectedBodyName(current.name);
                break;
              }
              current = current.parent;
            }
          }}
        >
          {replay ? (
            <group>
              <Suspense fallback={null}>
                <ReplayGolfer {...replay} />
              </Suspense>
            </group>
          ) : useURDF ? (
            <URDFViewer
              model={urdfModel}
              jointAngles={urdfJointAngles}
              showAxes={showJointAxes}
              selectedBodyName={selectedBodyName}
              onSelectBody={(name) => {
                setSelectedBodyName(name);
                // The parent group click event will capture the object ref
              }}
              rootRef={rootRef}
            />
          ) : (
            <GolferModel
              frame={frame}
              rootRef={rootRef}
              selectedBodyName={selectedBodyName}
              onSelectBody={(name) => {
                setSelectedBodyName(name);
              }}
            />
          )}
        </group>

        {!replay && <ClubTrajectory frames={frames} />}
        {!replay && <ForceColorLayer rootRef={rootRef} segmentIds={segmentIds} forces={segmentForces} scale={forceScale} />}

        {/* See issue #1179, #1199, #11308: Force/torque overlays */}
        {!replay && <ForceOverlayComponent glyphs={glyphs} />}

        <axesHelper args={[1]} />
        <Lighting preset={lighting} subject={rootRef} />
      </Canvas>
      {/* Legend overlay for force/torque glyphs (ADR-0052, #11308) */}
      {!replay && glyphs && (
        <ForceLegend glyphs={glyphs} className="absolute bottom-16 right-4 z-20 max-w-xs" />
      )}
      {!replay && (
        <details className="absolute right-2 top-14 sm:top-2 z-30 max-h-[70%] max-w-[calc(100%-1rem)] open:w-80 overflow-auto rounded-lg bg-surface/95 text-token-text border border-token-border shadow-xl [&:not([open])>div]:hidden">
          <summary className="touch-target cursor-pointer px-3 py-2 text-sm font-semibold">
            Segment Force Colors
          </summary>
          <div>
            <ForceColorControls scale={forceScale} onChange={setForceScale} />
            {!segmentIds.some(id => Object.prototype.hasOwnProperty.call(segmentForces, id) && segmentForces[id] !== null) &&
              <p className="px-3 pb-3 text-sm">Axial load data unavailable for this frame.</p>}
          </div>
        </details>
      )}

      {/* Floating Interactive Controls Panel. #14279: below sm the groups wrap
          inside the canvas width instead of overflowing a phone screen. */}
      <div className="absolute bottom-4 left-1/2 transform -translate-x-1/2 flex flex-wrap justify-center items-center gap-2 w-max max-w-[calc(100%-1rem)] bg-black/75 backdrop-blur-md px-4 py-2 rounded-2xl sm:rounded-full border border-white/10 shadow-xl z-20">
        {/* Camera Views */}
        <div className="flex items-center gap-1 border-r border-white/10 pr-2">
          <span className="text-[10px] text-gray-400 uppercase font-bold tracking-wider mr-1">View</span>
          <button
            onClick={() => handleCameraPreset('front')}
            className="px-2 py-1 text-xs text-gray-300 hover:text-white rounded hover:bg-white/10 transition-colors"
          >
            Front
          </button>
          <button
            onClick={() => handleCameraPreset('side')}
            className="px-2 py-1 text-xs text-gray-300 hover:text-white rounded hover:bg-white/10 transition-colors"
          >
            Side
          </button>
          <button
            onClick={() => handleCameraPreset('top')}
            className="px-2 py-1 text-xs text-gray-300 hover:text-white rounded hover:bg-white/10 transition-colors"
          >
            Top
          </button>
          <button
            onClick={() => {
              setFollowTrack('body.pelvis');
              setFollowMode(!followMode);
            }}
            className={`px-2 py-1 text-xs rounded transition-colors ${
              followMode ? 'bg-blue-600 text-white font-semibold' : 'text-gray-300 hover:text-white hover:bg-white/10'
            }`}
          >
            Follow
          </button>
        </div>

        <label className="flex items-center gap-2 text-xs text-white/80">
          <span className="sr-only sm:not-sr-only">Lighting</span>
          <select
            aria-label="Lighting"
            className="rounded-lg border border-white/15 bg-black/60 px-2 py-1 text-white focus-visible:ring-2 focus-visible:ring-sky-300"
            value={lighting}
            onChange={e => setLighting(e.target.value as LightingPreset)}
          >
            <option value="crisp-morning">Crisp morning</option>
            <option value="golden-hour">Golden hour</option>
          </select>
        </label>

        {/* Transform Gizmo Controls */}
        <div className="flex items-center gap-1">
          <span className="hidden sm:inline text-[10px] text-gray-400 uppercase font-bold tracking-wider mr-1">Gizmo</span>
          <button
            disabled={!!replay}
            onClick={() => setTransformMode('translate')}
            className={`px-2 py-1 text-xs rounded transition-colors ${
              transformMode === 'translate' ? 'bg-blue-600 text-white font-semibold' : 'text-gray-300 hover:text-white hover:bg-white/10'
            }`}
          >
            Translate
          </button>
          <button
            disabled={!!replay}
            onClick={() => setTransformMode('rotate')}
            className={`px-2 py-1 text-xs rounded transition-colors ${
              transformMode === 'rotate' ? 'bg-blue-600 text-white font-semibold' : 'text-gray-300 hover:text-white hover:bg-white/10'
            }`}
          >
            Rotate
          </button>
          {selectedObject && (
            <button
              onClick={() => {
                setSelectedObject(null);
                setSelectedBodyName(null);
              }}
              className="px-2 py-1 text-xs text-red-400 hover:text-red-300 rounded hover:bg-white/10 transition-colors ml-1"
            >
              Clear
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
