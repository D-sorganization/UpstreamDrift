import { act, type ReactNode, type RefObject } from 'react';
import { createRoot, extend } from '@react-three/fiber';
import * as THREE from 'three';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { GolferModel } from '@/components/visualization/GolferModel';
import { logger } from '@/utils/logger';
import { daylight } from './daylight';
import { Lighting } from './Lighting';

// The HDR map needs a GPU; lights, meshes and frame callbacks below are real.
vi.mock('@react-three/drei', () => ({ Environment: () => null }));
vi.mock('@/utils/logger', () => ({ logger: { warn: vi.fn(), error: vi.fn() } }));
// Leave the club STL pending; the golfer draws its placeholder head.
vi.mock('@/components/visualization/clubHeadAssets', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/components/visualization/clubHeadAssets')>();
  return {
    ...actual,
    loadClubHead: () => new Promise(() => {}),
  };
});

extend(THREE as never);
(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

function renderer(canvas: HTMLCanvasElement) {
  return {
    domElement: canvas, render: vi.fn(), setSize: vi.fn(), setPixelRatio: vi.fn(),
    shadowMap: {}, toneMappingExposure: 1,
  };
}

let dispose = () => {};
afterEach(async () => {
  await act(async () => dispose());
  vi.mocked(logger.warn).mockClear();
});

type SubjectRef = RefObject<THREE.Group | null>;

async function mount(initial: THREE.Group | null, model?: (ref: SubjectRef) => ReactNode) {
  const subject: SubjectRef = { current: initial };
  const canvas = document.createElement('canvas');
  const root = createRoot(canvas);
  const gl = renderer(canvas);
  await root.configure({
    gl: gl as never, frameloop: 'never', size: { width: 1, height: 1, top: 0, left: 0 },
  });
  let store!: ReturnType<typeof root.render>;
  const show = (preset: 'crisp-morning' | 'golden-hour') => act(async () => {
    store = root.render(<><Lighting preset={preset} subject={subject} />{model?.(subject)}</>);
  });
  await show('crisp-morning');
  dispose = () => root.unmount();
  let time = 0;
  const frame = (count = 1) => act(async () => {
    for (let i = 0; i < count; i++) store.getState().advance(++time);
  });
  const { scene } = store.getState();
  const light = () => scene.children.find(
    (child): child is THREE.DirectionalLight => child instanceof THREE.DirectionalLight,
  )!;
  const planes = () => (scene.children.find(child => child instanceof THREE.Group)!
    .children as THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>[]);
  const turf = () => scene.children.find(
    (child): child is THREE.Mesh => child instanceof THREE.Mesh
      && child.geometry instanceof THREE.CircleGeometry,
  )!;
  return { subject, gl, show, frame, light, planes, turf };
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
    const { frame, planes, turf } = await mount(subject);
    await frame();
    const [left, right, ball] = planes();
    // Decals sit clearly above the turf, or they z-fight or vanish beneath it.
    for (const decal of [left, ball]) {
      expect(decal.position.y - turf().position.y).toBeGreaterThan(1e-3);
    }
    // Soft radial alpha: without it each contact is an opaque rectangle.
    const { data, width, height } = (ball.material.map as THREE.DataTexture).image;
    const alpha = (x: number, y: number) => data![(y * width + x) * 4 + 3];
    expect(alpha(width / 2, height / 2)).toBeGreaterThan(200);
    expect(alpha(0, 0)).toBeLessThan(10);
    expect(ball.material.transparent).toBe(true);
    expect(ball.material.depthWrite).toBe(false);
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

  it('matches every anchor on the shipped golfer and ball', async () => {
    const { frame, planes } = await mount(null, ref => <GolferModel frame={null} rootRef={ref} />);
    await frame(300);
    expect(planes().map(plane => plane.visible)).toEqual([true, true, true]);
    expect(logger.warn).not.toHaveBeenCalled();
  });

  it('warns once when a renamed anchor stays unmatched', async () => {
    const { frame } = await mount(rig('left_leg', 'right_leg', 'sphere_07'));
    await frame();
    expect(logger.warn).not.toHaveBeenCalled(); // The model may still be loading.
    await frame(300);
    expect(logger.warn).toHaveBeenCalledTimes(1);
    expect(logger.warn).toHaveBeenCalledWith('Lighting: no contact shadow for: ball');
  });

  it('hides stale contacts and warns once when the subject goes away', async () => {
    const { subject, frame, planes } = await mount(rig('left_leg', 'right_leg', 'golf_ball'));
    await frame();
    expect(planes().map(plane => plane.visible)).toEqual([true, true, true]);
    subject.current = null;
    await frame(300);
    expect(planes().map(plane => plane.visible)).toEqual([false, false, false]);
    expect(logger.warn).toHaveBeenCalledTimes(1);
    expect(logger.warn).toHaveBeenCalledWith(
      'Lighting: no contact shadow for: left foot, right foot, ball');
  });
});
