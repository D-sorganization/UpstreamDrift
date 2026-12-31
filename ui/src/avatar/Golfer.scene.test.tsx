/** Runs Golfer in a real R3F root (fake WebGL renderer), so poses are read back from the scene graph. */
import { act } from 'react';
import { advance, createRoot, extend, type ReconcilerRoot } from '@react-three/fiber';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import raw from '../replay/__fixtures__/golden_swing_recording.json';
import { parseReplayRecording, replayTransformToThree } from '../replay/pose';
import { Golfer, type RenderSample, type ReplayView } from './Golfer';

const mocks = vi.hoisted(() => ({ useGLTF: vi.fn() }));
vi.mock('@react-three/drei', () => ({ useGLTF: mocks.useGLTF }));

extend({ ...THREE } as unknown as Parameters<typeof extend>[0]); // what <Canvas> does
const recording = parseReplayRecording(raw);
const at = (t: number, track: string) =>
  replayTransformToThree(recording.frames.find(f => f.t_s === t)!.transforms[track]);

/** Counts like WebGLInfo with autoReset off: totals grow until someone resets them. */
function fakeRenderer(canvas: HTMLCanvasElement) {
  const info = {
    autoReset: true,
    render: { calls: 900, triangles: 9000 }, // left over from before the replay mounted
    reset() { info.render = { calls: 0, triangles: 0 }; },
  };
  return {
    domElement: canvas, info, shadowMap: {}, next: { calls: 10, triangles: 100 },
    xr: { enabled: false, addEventListener() {}, removeEventListener() {} },
    setPixelRatio() {}, setSize() {}, dispose() {}, forceContextLoss() {},
    render() {
      info.render.calls += this.next.calls;
      info.render.triangles += this.next.triangles;
    },
  };
}

let root: ReconcilerRoot<HTMLCanvasElement>;
let gl: ReturnType<typeof fakeRenderer>;
let scene: THREE.Scene;
let clock = 0;

async function show(view: ReplayView | null) {
  await act(async () => {
    scene = root.render(view && <Golfer {...view} />).getState().scene;
  });
}
const frame = (dt = 0) => act(async () => advance((clock += dt)));
const world = (name: string) => scene.getObjectByName(name)!.getWorldPosition(new THREE.Vector3());

beforeEach(async () => {
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true);
  mocks.useGLTF.mockReset();
  clock = 0;
  const canvas = document.createElement('canvas');
  gl = fakeRenderer(canvas);
  root = createRoot(canvas);
  await root.configure({
    gl: gl as unknown as THREE.WebGLRenderer,
    frameloop: 'never',
    size: { width: 1280, height: 720, top: 0, left: 0 },
  });
});
afterEach(async () => {
  await act(async () => root.unmount());
  vi.unstubAllGlobals();
});

describe('Golfer in a live scene', () => {
  it('moves the markers to the recorded pose for the requested time', async () => {
    for (const t of [0, recording.impact_t_s]) {
      await show({ recording, seconds: t });
      await frame();
      for (const track of ['club', 'ball']) {
        expect(world(track).distanceTo(at(t, track).position), `${track} @ ${t}`).toBeLessThan(1e-9);
      }
    }
  });

  it('poses the loaded glTF node, leaving the loader cache alone', async () => {
    const gltf = await new GLTFLoader().parseAsync(JSON.stringify({
      asset: { version: '2.0' }, scenes: [{ nodes: [0] }], nodes: [{ name: 'Handle' }],
    }), '');
    mocks.useGLTF.mockReturnValue(gltf);
    const avatar = { url: '/a.glb', bindings: { club: 'Handle' }, sizeBytes: 1 };
    await show({ recording, seconds: recording.impact_t_s, avatar });
    await frame();
    expect(world('Handle').distanceTo(at(recording.impact_t_s, 'club').position)).toBeLessThan(1e-9);
    expect(gltf.scene.getObjectByName('Handle')!.position.length()).toBe(0);
    // The bound club and every body track belong to the rig; only the ball needs a marker.
    expect(scene.getObjectByName('club')).toBeUndefined();
    expect(scene.getObjectByName('pelvis')).toBeUndefined();
    expect(scene.getObjectByName('ball')).toBeDefined();
  });

  it('reports the peak frame of each window, not a running total', async () => {
    const samples: RenderSample[] = [];
    await show({ recording, seconds: 0, onMetrics: s => samples.push(s) });
    expect(gl.info.autoReset).toBe(false);
    await frame(); // first draw; its counters are read by the next frame
    for (let i = 0; i < 4; i++) await frame(0.25);
    expect(samples).toEqual([expect.objectContaining({ fps: 4, calls: 10, triangles: 100 })]);
    gl.next = { calls: 4, triangles: 40 };
    await frame(0.5); // still reads the last 10-call draw
    await frame(0.5);
    await frame(1);
    expect(samples.slice(1).map(s => s.calls)).toEqual([10, 4]);
    await show(null);
    expect(gl.info.autoReset).toBe(true);
    expect(gl.info.render.calls).toBe(0);
  });
});
