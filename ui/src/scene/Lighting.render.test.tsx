import { act } from 'react';
import { createRoot, extend } from '@react-three/fiber';
import * as THREE from 'three';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { daylight } from './daylight';
import { Lighting } from './Lighting';

// The HDR map needs a GPU; lights, meshes and frame callbacks below are real.
vi.mock('@react-three/drei', () => ({ Environment: () => null }));

extend(THREE as never);
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

function renderer(canvas: HTMLCanvasElement) {
  return {
    domElement: canvas, render: vi.fn(), setSize: vi.fn(), setPixelRatio: vi.fn(),
    shadowMap: {}, toneMappingExposure: 1,
  };
}

let dispose = () => {};
afterEach(() => act(async () => dispose()));

async function mount(subject: THREE.Group) {
  const canvas = document.createElement('canvas');
  const root = createRoot(canvas);
  const gl = renderer(canvas);
  await root.configure({
    gl: gl as never, frameloop: 'never', size: { width: 1, height: 1, top: 0, left: 0 },
  });
  let store!: ReturnType<typeof root.render>;
  const show = (preset: 'crisp-morning' | 'golden-hour') => act(async () => {
    store = root.render(<Lighting preset={preset} subject={{ current: subject }} />);
  });
  await show('crisp-morning');
  dispose = () => root.unmount();
  let time = 0;
  const frame = () => act(async () => store.getState().advance(++time));
  const { scene } = store.getState();
  const light = () => scene.children.find(
    (child): child is THREE.DirectionalLight => child instanceof THREE.DirectionalLight,
  )!;
  const planes = () => (scene.children.find(child => child instanceof THREE.Group)!
    .children as THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>[]);
  return { gl, show, frame, light, planes };
}

function rig(...names: string[]) {
  const subject = new THREE.Group();
  for (const name of names) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, 0.1));
    mesh.name = name;
    mesh.position.y = 0.05;
    subject.add(mesh);
  }
  return subject;
}

describe('Lighting rendering', () => {
  it('casts sun shadows from the preset sun vector', async () => {
    const { gl, show, frame, light } = await mount(rig());
    for (const preset of ['crisp-morning', 'golden-hour'] as const) {
      await show(preset);
      await frame();
      expect(light().castShadow).toBe(true);
      expect(light().position.toArray()).toEqual([...daylight[preset].sun]);
      expect(gl.toneMappingExposure).toBe(daylight[preset].exposure);
    }
  });

  it('grounds a named rig and fades the ball contact as it lifts', async () => {
    const subject = rig('left_leg', 'golf_ball');
    const { frame, planes } = await mount(subject);
    await frame();
    const [left, right, ball] = planes();
    for (const mesh of subject.children) {
      expect(mesh.castShadow).toBe(true);
      expect(mesh.receiveShadow).toBe(true);
    }
    expect([left.visible, right.visible, ball.visible]).toEqual([true, false, true]);
    const grounded = ball.material.opacity;
    expect(grounded).toBeGreaterThan(0);
    subject.children[1].position.y = 1;
    await frame();
    expect(ball.material.opacity).toBeLessThan(grounded);
    expect(ball.material.opacity).toBeCloseTo(0);
  });

  it('keeps contact planes hidden for an unmatched rig', async () => {
    const { frame, planes } = await mount(rig('torso'));
    await frame();
    expect(planes().map(plane => plane.visible)).toEqual([false, false, false]);
  });
});
