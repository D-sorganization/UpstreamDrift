import * as THREE from 'three';
import { expect, it } from 'vitest';
import raw from '../replay/__fixtures__/golden_swing_recording.json';
import { parseReplayRecording, replayTransformToThree } from '../replay/pose';
import { bindRig, poseRig, renderBudget, replayFollowPosition } from './retarget';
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

it('composes a non-identity bind rotation in the track frame', () => {
  const copy = structuredClone(raw);
  copy.bind_pose_offsets['body.pelvis'].quaternion_wxyz = [Math.SQRT1_2, Math.SQRT1_2, 0, 0];
  const turned = parseReplayRecording(copy);
  const scene = new THREE.Group();
  const hip = new THREE.Bone();
  hip.name = 'Hip';
  scene.add(hip);
  const rig = bindRig(scene, turned, { 'body.pelvis': 'Hip' });
  poseRig(rig, turned, 0);
  const track = replayTransformToThree(turned.frames[0].transforms['body.pelvis']).quaternion.normalize();
  const bind = replayTransformToThree(turned.bind_pose_offsets['body.pelvis']).quaternion.normalize();
  const got = rig.getObjectByName('Hip')!.getWorldQuaternion(new THREE.Quaternion());
  expect(Math.abs(got.dot(track.multiply(bind)))).toBeCloseTo(1, 12);
});

it('follows the requested track and falls back to the pelvis', () => {
  const frame = rec.frames[0].transforms;
  expect(replayFollowPosition(rec, 0, 'ball')).toEqual(replayTransformToThree(frame.ball).position);
  expect(replayFollowPosition(rec, 0, 'absent')).toEqual(replayTransformToThree(frame['body.pelvis']).position);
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

it('rejects non-numeric, non-finite and out-of-range budget inputs', () => {
  const bad = (fn: () => unknown, name: string) =>
    expect(fn, name).toThrow(new RegExp(name));
  for (const v of [true, '1280', null, undefined, NaN, Infinity, -Infinity]) {
    bad(() => renderBudget(v as unknown as number, 60, 100), 'width');
    bad(() => renderBudget(1280, v as unknown as number, 100), 'fps');
    bad(() => renderBudget(1280, 60, v as unknown as number), 'calls');
  }
  bad(() => renderBudget(-1, 60, 100), 'width');
  bad(() => renderBudget(1280, -1, 100), 'fps');
  bad(() => renderBudget(1280, 60, -1), 'calls');
  bad(() => renderBudget(1280, 60, 1.5), 'calls');
  // Valid zero boundaries stay meaningful: a zero-size viewport is low, zero fps/calls miss budget.
  expect(renderBudget(0, 0, 0)).toMatchObject({ low: true, targetFps: 30, withinBudget: false });
});

it('keeps the low preset effect-free and flags a missed frame or call budget', () => {
  expect(renderBudget(390, 30, 300)).toMatchObject({ low: true, targetFps: 30, withinBudget: true });
  expect(renderBudget(390, 29, 290).withinBudget).toBe(false);
  expect(renderBudget(1280, 60, 301).withinBudget).toBe(false);
  expect(renderBudget(1280, 59, 100).withinBudget).toBe(false);
});
