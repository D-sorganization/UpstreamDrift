import { Component, Suspense, useEffect, useMemo, useRef, type ReactNode } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { useGLTF } from '@react-three/drei';
import * as THREE from 'three';
import type { ReplayRecording } from '../replay/pose';
import { BALL_RADIUS_M } from '../components/visualization/ballGeometry';
import { bindRig, poseRig, renderBudget, type Bindings } from './retarget';

export interface ReplayView {
  recording: ReplayRecording;
  seconds: number;
  /** Verified, self-contained Y-up GLB and track-to-node mapping. */
  avatar?: { url: string; bindings: Bindings; sizeBytes: number };
  onMetrics?: (sample: RenderSample) => void;
}

export interface RenderSample extends ReturnType<typeof renderBudget> {
  fps: number;
  calls: number;
  triangles: number;
  avatarBytes: number;
}

function measurePasses(info: THREE.WebGLInfo) {
  // Keep the shadow pass in the counters. Reset once per complete frame.
  const previous = info.autoReset;
  info.autoReset = false;
  info.reset();
  return () => {
    info.reset();
    info.autoReset = previous;
  };
}

function Telemetry({ onMetrics, avatar }: ReplayView) {
  const gl = useThree(s => s.gl);
  const window = useRef({ frames: 0, seconds: 0, calls: 0, triangles: 0 });
  useEffect(() => measurePasses(gl.info), [gl]);
  useFrame(({ size }, dt) => {
    const stats = window.current;
    const { calls, triangles } = gl.info.render;
    gl.info.reset();
    if (!calls) return;
    stats.frames++;
    stats.seconds += dt;
    stats.calls = Math.max(stats.calls, calls);
    stats.triangles = Math.max(stats.triangles, triangles);
    if (stats.seconds < 1) return;
    const fps = stats.frames / stats.seconds;
    onMetrics?.({
      fps, calls: stats.calls, triangles: stats.triangles,
      avatarBytes: avatar?.sizeBytes ?? 0,
      ...renderBudget(size.width, fps, stats.calls),
    });
    window.current = { frames: 0, seconds: 0, calls: 0, triangles: 0 };
  }, -2);
  return null;
}

function LoadedRig({ avatar, recording, seconds }: ReplayView & { avatar: NonNullable<ReplayView['avatar']> }) {
  const { scene } = useGLTF(avatar.url, false, true);
  const rig = useMemo(() => bindRig(scene, recording, avatar.bindings), [scene, recording, avatar.bindings]);
  useFrame(() => poseRig(rig, recording, seconds), -1);
  return <primitive object={rig} />;
}

function Markers({ recording, seconds, avatar }: ReplayView) {
  const group = useRef<THREE.Group>(null);
  useFrame(() => {
    if (group.current) poseRig(group.current, recording, seconds);
  }, -1);
  return (
    <group ref={group}>
      {recording.tracks.map(track => {
        if (avatar && (track.startsWith('body.') || avatar.bindings[track])) return null;
        const ball = track === 'ball', club = track === 'club';
        return (
          <mesh key={track} name={track.replace(/^body\./, '')} userData={{ replayTrack: track }}
            castShadow receiveShadow>
            {ball ? <sphereGeometry args={[BALL_RADIUS_M, 20, 12]} />
              : club ? <boxGeometry args={[0.1, 0.05, 0.075]} />
              : <capsuleGeometry args={track === 'body.pelvis' ? [0.13, 0.24, 6, 12] : [0.055, 0.18, 4, 10]} />}
            <meshStandardMaterial color={ball ? '#ffffff' : club ? '#9ca8b9' : '#2876ad'}
              metalness={club ? 0.75 : 0} roughness={club ? 0.28 : 0.7} />
          </mesh>
        );
      })}
    </group>
  );
}

/** A failed avatar load or binding throws; Suspense cannot catch it. */
class AvatarBoundary extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

/** Presentation only. The caller owns the clock, including the exact impact sample. */
export function Golfer(view: ReplayView) {
  return (
    <>
      {view.onMetrics && <Telemetry {...view} />}
      <AvatarBoundary key={view.avatar?.url} fallback={<Markers recording={view.recording} seconds={view.seconds} />}>
        <Suspense fallback={<Markers recording={view.recording} seconds={view.seconds} />}>
          {view.avatar && <LoadedRig {...view} avatar={view.avatar} />}
          <Markers {...view} />
        </Suspense>
      </AvatarBoundary>
    </>
  );
}
