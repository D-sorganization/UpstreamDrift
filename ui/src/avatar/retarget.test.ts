import * as THREE from 'three';
import { expect, it } from 'vitest';
import raw from '../replay/__fixtures__/golden_swing_recording.json';
import { parseReplayRecording, replayTransformToThree } from '../replay/pose';
import { bindRig, poseRig, renderBudget } from './retarget';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

const rec = parseReplayRecording(raw);

it('retargets nested glTF nodes in parent order, preserving the source and world impact', async () => {
  const { scene } = await new GLTFLoader().parseAsync(JSON.stringify({
    asset: { version: '2.0' }, scenes: [{ nodes: [0] }],
    nodes: [{ name: 'Hip', children: [1] }, { name: 'Handle' },],
  }), '');
  const before = JSON.stringify(rec);
  const rig = bindRig(scene, rec, { club: 'Handle', 'body.pelvis': 'Hip' });
  for (const hz of [30, 60, 144]) {
    for (let i = 0; i / hz < rec.impact_t_s; i++) poseRig(rig, rec, i / hz);
    poseRig(rig, rec, rec.impact_t_s);
    const frame = rec.frames.find(f => f.t_s === rec.impact_t_s)!;
    const club = replayTransformToThree(frame.transforms.club);
    const handle = rig.getObjectByName('Handle')!;
    expect(handle.getWorldPosition(new THREE.Vector3()).distanceTo(club.position)).toBeLessThan(1e-12);
    expect(Math.abs(handle.getWorldQuaternion(new THREE.Quaternion()).dot(club.quaternion.normalize()))).toBeCloseTo(1, 12);
    const hip = replayTransformToThree(frame.transforms['body.pelvis']);
    const offset = replayTransformToThree(rec.bind_pose_offsets['body.pelvis']);
    const expected = offset.position.applyQuaternion(hip.quaternion.normalize()).add(hip.position);
    expect(rig.getObjectByName('Hip')!.position.distanceTo(expected)).toBeLessThan(1e-12);
  }
  expect(scene.children[0].position.length()).toBe(0);
  expect(JSON.stringify(rec)).toBe(before);
});

it('rejects missing, unknown and ambiguous bindings', () => {
  const scene = new THREE.Group();
  const hip = new THREE.Bone();
  hip.name = 'Hip';
  scene.add(hip);
  expect(() => bindRig(scene, rec, { club: 'Absent' })).toThrow(/Absent/);
  expect(() => bindRig(scene, rec, { unknown: 'Hip' })).toThrow(/unknown/);
  expect(() => bindRig(scene, rec, { ball: 'Hip', club: 'Hip' })).toThrow(/Hip/);
  scene.add(hip.clone());
  expect(() => bindRig(scene, rec, { club: 'Hip' })).toThrow(/Hip/);
});

it('keeps the low preset effect-free and flags a missed frame or call budget', () => {
  expect(renderBudget(390, 30, 300)).toMatchObject({ low: true, targetFps: 30, withinBudget: true });
  expect(renderBudget(390, 29, 290).withinBudget).toBe(false);
  expect(renderBudget(1280, 60, 301).withinBudget).toBe(false);
  expect(renderBudget(1280, 59, 100).withinBudget).toBe(false);
});
