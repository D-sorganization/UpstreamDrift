import { fireEvent, render } from '@testing-library/react';
import { screen, waitFor } from '@testing-library/dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import * as THREE from 'three';
import raw from '@/replay/__fixtures__/golden_swing_recording.json';
import { parseReplayRecording, replayTransformToThree } from '@/replay/pose';
import { Scene3D, type CameraCommand } from './Scene3D';

const frameCallbacks: (() => void)[] = [];
const controls = {
  object: { position: new THREE.Vector3(3, 2, 3), up: new THREE.Vector3(0, 1, 0) },
  target: new THREE.Vector3(),
  update: vi.fn(),
};

vi.mock('@react-three/fiber', () => ({
  Canvas: ({ children, dpr }: { children: React.ReactNode; dpr?: number }) => (
    <div data-testid="canvas-mock" data-dpr={dpr}>{children}</div>
  ),
  useFrame: (callback: () => void) => {
    frameCallbacks.push(callback);
  },
}));
vi.mock('@react-three/drei', () => ({
  OrbitControls: ({ ref }: { ref: { current: unknown } }) => {
    ref.current = controls;
    return null;
  },
  Grid: () => null,
  TransformControls: () => <div data-testid="transform-controls" />,
}));
vi.mock('./SceneEnvironment', () => ({ SceneEnvironment: () => null }));
vi.mock('./ForceOverlay', () => ({ ForceOverlay: () => <div data-testid="force-overlay" /> }));
vi.mock('@/avatar/Golfer', () => ({
  Golfer: () => <mesh name="pelvis" data-testid="replay-golfer" />,
}));

const recording = parseReplayRecording(raw);
const replay = { recording, seconds: recording.impact_t_s };
const impact = recording.frames.find(f => f.t_s === recording.impact_t_s)!.transforms;

function tick() {
  for (const callback of frameCallbacks.splice(0)) callback();
}

describe('Scene3D replay', () => {
  beforeEach(() => {
    frameCallbacks.length = 0;
    controls.target.set(0, 0, 0);
  });

  it('mounts the golfer read-only, without editing or overlays', async () => {
    const onGizmoDrag = vi.fn();
    render(<Scene3D engine="mujoco" frame={null} replay={replay} onGizmoDrag={onGizmoDrag} />);
    fireEvent.click(await screen.findByTestId('replay-golfer'));
    expect(screen.queryByTestId('transform-controls')).toBeNull();
    expect(screen.queryByTestId('force-overlay')).toBeNull();
    expect(screen.queryByText('Segment Force Colors')).toBeNull();
    expect(screen.queryByText('Clear')).toBeNull();
    expect(screen.getByText('Translate')).toBeDisabled();
    expect(screen.getByText('Rotate')).toBeDisabled();
    expect(screen.getByTestId('canvas-mock')).toHaveAttribute('data-dpr', '1');
    expect(onGizmoDrag).not.toHaveBeenCalled();
  });

  it.each([
    ['follow_ball', 'ball'],
    ['follow_club', 'club'],
  ])('%s tracks the recorded %s position', async (preset, track) => {
    const command: CameraCommand = { preset, seq: 1 };
    render(<Scene3D engine="mujoco" frame={null} replay={replay} cameraCommand={command} />);
    const want = replayTransformToThree(impact[track]).position;
    await waitFor(() => {
      tick();
      expect(screen.getByText('Follow').className).toContain('bg-blue-600');
      expect(controls.target.distanceTo(want)).toBeLessThan(1e-12);
    });
  });

  it('tracks the pelvis from the Follow button after a static preset', () => {
    const { rerender } = render(<Scene3D engine="mujoco" frame={null} replay={replay} />);
    fireEvent.click(screen.getByText('Front'));
    frameCallbacks.length = 0;
    fireEvent.click(screen.getByText('Follow'));
    rerender(<Scene3D engine="mujoco" frame={null} replay={replay} />);
    tick();
    const want = replayTransformToThree(impact['body.pelvis']).position;
    expect(controls.target.distanceTo(want)).toBeLessThan(1e-12);
  });
});
