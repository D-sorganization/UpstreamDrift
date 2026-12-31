import * as THREE from 'three';
import { clone } from 'three/examples/jsm/utils/SkeletonUtils.js';
import { replayTransformToThree, sampleReplayPose, type ReplayRecording } from '../replay/pose';

export type Bindings = Readonly<Record<string, string>>;

/** Clone bones as well as scene nodes. Never pose the loader cache. */
export function bindRig(source: THREE.Object3D, rec: ReplayRecording, bindings: Bindings) {
  const rig = clone(source);
  const nodes = new Map<string, THREE.Object3D[]>();
  rig.traverse(node => {
    if (node instanceof THREE.Mesh) {
      node.castShadow = node.receiveShadow = true;
      // Animated limbs can move beyond a bind-pose bounding sphere.
      if (node instanceof THREE.SkinnedMesh) node.frustumCulled = false;
    }
    nodes.set(node.name, [...nodes.get(node.name) ?? [], node]);
  });
  const used = new Set<string>();
  for (const [track, name] of Object.entries(bindings)) {
    if (!rec.tracks.includes(track)) throw new Error(`Unknown replay track: ${track}`);
    const targets = nodes.get(name);
    if (!name || targets?.length !== 1 || used.has(name)) {
      throw new Error(`Missing or ambiguous glTF node: ${name}`);
    }
    used.add(name);
    targets[0].userData.replayTrack = track;
  }
  return rig;
}

/** World-from-track × track-from-bind, then undo the already posed parent. */
export function poseRig(root: THREE.Object3D, rec: ReplayRecording, seconds: number) {
  const pose = sampleReplayPose(rec, seconds);
  root.parent?.updateWorldMatrix(true, false);
  root.traverse(node => {
    const key = node.userData.replayTrack as string | undefined;
    if (key && pose[key]) {
      const { position, quaternion } = replayTransformToThree(pose[key]);
      quaternion.normalize();
      if (rec.bind_pose_offsets[key]) {
        const bind = replayTransformToThree(rec.bind_pose_offsets[key]);
        position.add(bind.position.applyQuaternion(quaternion));
        quaternion.multiply(bind.quaternion.normalize());
      }
      if (node.parent) {
        position.applyMatrix4(new THREE.Matrix4().copy(node.parent.matrixWorld).invert());
        const rotation = new THREE.Quaternion();
        node.parent.matrixWorld.decompose(new THREE.Vector3(), rotation, new THREE.Vector3());
        quaternion.premultiply(rotation.invert());
      }
      node.position.copy(position);
      node.quaternion.copy(quaternion);
      node.updateMatrix();
    }
    node.updateWorldMatrix(false, false);
  });
}

/** World position (Y-up) the follow camera tracks; falls back to the pelvis. */
export function replayFollowPosition(rec: ReplayRecording, seconds: number, track: string) {
  const pose = sampleReplayPose(rec, seconds);
  return replayTransformToThree(pose[track] ?? pose['body.pelvis'] ?? pose.club).position;
}

function budgetInput(v: number, name: string, integer = false) {
  // typeof rejects bool/string/null; isFinite rejects NaN and infinities.
  if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || (integer && !Number.isInteger(v))) {
    throw new Error(`${name} must be a ${integer ? 'non-negative integer' : 'non-negative finite number'}, got ${String(v)}`);
  }
  return v;
}

export function renderBudget(width: number, fps: number, calls: number) {
  budgetInput(width, 'width');
  budgetInput(fps, 'fps');
  budgetInput(calls, 'calls', true);
  const low = width < 640;
  const targetFps = low ? 30 : 60;
  return { low, targetFps, withinBudget: fps >= targetFps && calls <= 300 };
}
