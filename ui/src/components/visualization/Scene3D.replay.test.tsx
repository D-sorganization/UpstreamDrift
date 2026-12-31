import { fireEvent, render } from '@testing-library/react';
import { screen, waitFor } from '@testing-library/dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import * as THREE from 'three';
import raw from '@/replay/__fixtures__/golden_swing_recording.json';
import { parseReplayRecording, replayTransformToThree } from '@/replay/pose';
import type { GlyphSetV1 } from '@/types/glyphs';
import { Scene3D, type CameraCommand } from './Scene3D';

const frameCallbacks: (() => void)[] = [];
const controls = {
  object: { position: new THREE.Vector3(3, 2, 3), up: new THREE.Vector3(0, 1, 0) },
  target: new THREE.Vector3(),
  update: vi.fn(),
};

vi.mock('@react-three/fiber', () => ({
  Canvas: ({ children, dpr, frameloop }: { children: React.ReactNode; dpr?: number; frameloop?: string }) => (
    <div data-testid="canvas-mock" data-dpr={dpr} data-render={frameloop}>{children}</div>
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
  TransformControls: ({ onObjectChange }: { onObjectChange: () => void }) => (
    <button data-testid="transform-controls" onClick={onObjectChange} />
  ),
}));
vi.mock('@/scene/Lighting', () => ({ Lighting: () => null }));
vi.mock('./ForceOverlay', () => ({ ForceOverlay: () => <div data-testid="force-overlay" /> }));
// R3F events carry the hit object; jsdom's do not, so attach one as the click bubbles.
const hit = vi.hoisted(() => ({ attach: (event: object) => void event }));
hit.attach = event => {
  const object = new THREE.Object3D();
  object.name = 'pelvis';
  new THREE.Group().add(object);
  Object.assign(event, { object });
};
vi.mock('@/avatar/Golfer', () => ({
  Golfer: () => <mesh data-testid="replay-golfer" onClick={e => hit.attach(e)} />,
}));
vi.mock('./GolferModel', () => ({
  GolferModel: () => <mesh data-testid="live-golfer" onClick={e => hit.attach(e)} />,
  ClubTrajectory: () => <div data-testid="club-trail" />,
}));
vi.mock('./ForceColorLayer', () => ({ ForceColorLayer: () => <div data-testid="force-colors" /> }));
vi.mock('./ForceLegend', () => ({ ForceLegend: () => <div data-testid="force-legend" /> }));

const recording = parseReplayRecording(raw);
const glyphs = {} as GlyphSetV1; // presence only; the overlays that read it are mocked
const OVERLAYS = ['force-overlay', 'force-legend', 'force-colors', 'club-trail'];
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

  it('redraws an empty simulation on demand and switches to continuous replay', () => {
    const { rerender } = render(<Scene3D engine="mujoco" frame={null} />);
    expect(screen.getByTestId('canvas-mock')).toHaveAttribute('data-render', 'demand');
    rerender(<Scene3D engine="mujoco" frame={null} replay={replay} />);
    expect(screen.getByTestId('canvas-mock')).toHaveAttribute('data-render', 'always');
  });

  it('mounts the golfer read-only, without editing or overlays', async () => {
    const onGizmoDrag = vi.fn();
    render(<Scene3D engine="mujoco" frame={null} replay={replay} glyphs={glyphs} onGizmoDrag={onGizmoDrag} />);
    fireEvent.click(await screen.findByTestId('replay-golfer'));
    expect(screen.queryByTestId('transform-controls')).toBeNull();
    for (const overlay of OVERLAYS) expect(screen.queryByTestId(overlay), overlay).toBeNull();
    expect(screen.queryByText('Segment Force Colors')).toBeNull();
    expect(screen.queryByText('Clear')).toBeNull();
    expect(screen.getByText('Translate')).toBeDisabled();
    expect(screen.getByText('Rotate')).toBeDisabled();
    expect(screen.getByTestId('canvas-mock')).toHaveAttribute('data-dpr', '1');
    expect(onGizmoDrag).not.toHaveBeenCalled();
  });

  it('drops a live selection and its gizmo when replay starts', async () => {
    const onGizmoDrag = vi.fn();
    const props = { engine: 'mujoco', frame: null, glyphs, onGizmoDrag };
    const { rerender } = render(<Scene3D {...props} />);
    // Positive control: the same click does select, draw and drag outside replay.
    fireEvent.click(screen.getByTestId('live-golfer'));
    fireEvent.click(screen.getByTestId('transform-controls'));
    expect(onGizmoDrag).toHaveBeenCalledExactlyOnceWith('pelvis', [0, 0, 0], [0, 0, 0]);
    for (const overlay of OVERLAYS) expect(screen.getByTestId(overlay)).toBeInTheDocument();

    rerender(<Scene3D {...props} replay={replay} />);
    expect(await screen.findByTestId('replay-golfer')).toBeInTheDocument();
    expect(screen.queryByTestId('live-golfer')).toBeNull();
    expect(screen.queryByTestId('transform-controls')).toBeNull();
    expect(onGizmoDrag).toHaveBeenCalledOnce();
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
