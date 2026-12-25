import { render } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import * as THREE from 'three';
import raw from '../replay/__fixtures__/golden_swing_recording.json';
import { parseReplayRecording } from '../replay/pose';
import { Golfer } from './Golfer';

type Frame = (state: { size: { width: number } }, dt: number) => void;
const mocks = vi.hoisted(() => ({
  frames: [] as { callback: unknown; priority: number }[],
  info: { autoReset: true, reset: () => {}, render: { calls: 0, triangles: 0 } },
  useGLTF: vi.fn(),
}));

vi.mock('@react-three/fiber', () => ({
  useFrame: (callback: unknown, priority: number) => mocks.frames.push({ callback, priority }),
  useThree: (select: (s: unknown) => unknown) => select({ gl: { info: mocks.info } }),
}));
vi.mock('@react-three/drei', () => ({ useGLTF: mocks.useGLTF }));

const recording = parseReplayRecording(raw);
const view = { recording, seconds: 0 };
const avatar = { url: '/a.glb', bindings: { 'body.pelvis': 'Hip' }, sizeBytes: 123 };
const names = (root: HTMLElement) => [...root.querySelectorAll('mesh')].map(m => m.getAttribute('name'));

beforeEach(() => {
  mocks.frames.length = 0;
  mocks.info.autoReset = true;
  mocks.useGLTF.mockReset();
  // jsdom does not know the R3F intrinsic elements.
  vi.spyOn(console, 'error').mockImplementation(() => {});
});
afterEach(() => vi.restoreAllMocks());

describe('Golfer', () => {
  it('draws a marker for every track without an avatar', () => {
    const { container } = render(<Golfer {...view} />);
    expect(names(container)).toEqual(['pelvis', 'club', 'ball']);
  });

  it('loads the rig and keeps markers only for unbound tracks', () => {
    const scene = new THREE.Group();
    const hip = new THREE.Bone();
    hip.name = 'Hip';
    scene.add(hip);
    mocks.useGLTF.mockReturnValue({ scene });
    const { container } = render(<Golfer {...view} avatar={avatar} />);
    expect(mocks.useGLTF).toHaveBeenCalledWith('/a.glb', false, true);
    expect(container.querySelector('primitive')).not.toBeNull();
    expect(names(container)).toEqual(['club', 'ball']);
  });

  it('falls back to every marker when the avatar fails to load', () => {
    mocks.useGLTF.mockImplementation(() => {
      throw new Error('bad GLB');
    });
    const { container } = render(<Golfer {...view} avatar={avatar} />);
    expect(names(container)).toEqual(['pelvis', 'club', 'ball']);
  });

  it('reports peak counters once per second and restores autoReset', () => {
    mocks.useGLTF.mockReturnValue({ scene: new THREE.Group() });
    const onMetrics = vi.fn();
    const { unmount } = render(
      <Golfer {...view} avatar={{ ...avatar, bindings: {} }} onMetrics={onMetrics} />,
    );
    expect(mocks.info.autoReset).toBe(false);
    const sample = mocks.frames.find(f => f.priority === -2)!.callback as Frame;
    const step = (calls: number, triangles: number, dt: number) => {
      mocks.info.render = { calls, triangles };
      sample({ size: { width: 1280 } }, dt);
    };
    step(0, 0, 5); // nothing drawn yet: not counted
    step(10, 100, 0.5);
    expect(onMetrics).not.toHaveBeenCalled();
    step(8, 200, 0.5);
    expect(onMetrics).toHaveBeenCalledExactlyOnceWith({
      fps: 2, calls: 10, triangles: 200, avatarBytes: 123,
      low: false, targetFps: 60, withinBudget: false,
    });
    step(3, 30, 1);
    expect(onMetrics).toHaveBeenLastCalledWith(expect.objectContaining({ fps: 1, calls: 3, triangles: 30 }));
    unmount();
    expect(mocks.info.autoReset).toBe(true);
  });
});
