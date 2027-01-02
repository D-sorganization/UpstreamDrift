/** Display geometry around measured RW3 centers. World positions are Z-up, in metres. */
import { SKELETON_PAIRS } from '../rw3_viewer/core.mjs';

const BODY = 0x3a4350, TORSO = 0x8a94a3;
const SIDE = { L: 0x6084a0, R: 0xb67860 };

/** Use simultaneous samples so neither a travelling capture nor a raised club inflates the head. */
function headHeight(byItem) {
  const head = byItem.get('Head');
  let span = 0;
  for (const foot of [byItem.get('LFoot'), byItem.get('RFoot')]) {
    if (!head || !foot) continue;
    for (let f = 0; f < head.frames; f++) {
      if (head.valid[f] && foot.valid[f]) {
        const z = 3 * f + 2;
        span = Math.max(span, head.positions[z] - foot.positions[z]);
      }
    }
  }
  return span > 0 ? Math.min(0.27, Math.max(0.18, span / 7.5)) : 0.22;
}

function studioLights(THREE, group, bounds, floor) {
  const box = bounds.clone();
  if (box.isEmpty()) box.expandByPoint(new THREE.Vector3(0, 0, floor));
  box.min.z = Math.min(box.min.z, floor);
  const center = box.getCenter(new THREE.Vector3());
  // The bounding sphere encloses every pose in light space. Include mesh thickness.
  const r = Math.max(1, box.getSize(new THREE.Vector3()).length() / 2 + 0.35);
  const fill = new THREE.HemisphereLight(0xe2f1ff, 0x9fa6ae, 0.95);
  fill.position.set(0, 0, 1);
  const key = new THREE.DirectionalLight(0xfff1dc, 1.05);
  key.name = 'Key';
  key.position.set(0.8, -0.6, 1.6).setLength(3 * r).add(center);
  key.target.position.copy(center);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.normalBias = 0.002;
  Object.assign(key.shadow.camera, { left: -r, right: r, top: r, bottom: -r, near: r, far: 5 * r });
  key.shadow.camera.updateProjectionMatrix();
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(4 * r, 4 * r), new THREE.ShadowMaterial({ opacity: 0.48 }));
  ground.name = 'Floor';
  // Painted first and without depth: a swung club may pass below the floor and stays visible.
  ground.material.depthWrite = false; ground.renderOrder = -1;
  ground.position.copy(center).setZ(floor);
  ground.receiveShadow = true;
  group.add(fill, key, key.target, ground);
  return { key, fill, ground };
}

/** Radius at the proximal and distal sensor, in metres. The club stays a measured line. */
function radii(end) {
  if (end === 'UprBody') return [0.115, 0.165];
  if (end === 'Head') return [0.066, 0.05];
  if (end.endsWith('Shin')) return [0.087, 0.06];
  if (end.endsWith('Foot')) return [0.061, 0.036];
  return end.endsWith('Hand') ? [0.046, 0.029] : [0.064, 0.046];
}

export function createStudio(THREE, tracks, bounds, floor) {
  const object = new THREE.Group();
  const { key, fill, ground } = studioLights(THREE, object, bounds, floor);
  const byItem = new Map(tracks.map((track) => [track.item, track]));
  const updates = [], sides = [];
  const up = new THREE.Vector3(0, 1, 0), start = new THREE.Vector3(), delta = new THREE.Vector3();

  function mesh(parent, name, geometry, color) {
    const part = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color, roughness: 0.88 }));
    part.name = name;
    part.castShadow = true;
    parent.add(part);
    return part;
  }

  const sensor = byItem.get('Head');
  if (sensor) {
    const head = mesh(object, 'Head', new THREE.SphereGeometry(1, 32, 24), 0xc99e80);
    head.scale.set(0.75, 1, 0.85).multiplyScalar(headHeight(byItem) / 2);
    head.rotation.set(Math.PI / 2, 0, -Math.PI / 2, 'ZXY');
    const cap = mesh(head, 'Cap', new THREE.SphereGeometry(1.04, 32, 12, 0, Math.PI * 2, 0, 1.28), 0x376d73);
    const brim = mesh(cap, 'Brim', new THREE.CylinderGeometry(1, 1, 0.055, 32), 0x2b555d);
    brim.scale.set(0.85, 1, 0.66);
    brim.position.set(0, 0.3, -0.88);
    updates.push((frame) => {
      head.visible = Boolean(sensor.valid[frame]);
      if (head.visible) head.position.fromArray(sensor.positions, 3 * frame);
    });
  }

  for (const [a, b] of SKELETON_PAIRS) {
    const from = byItem.get(a), to = byItem.get(b);
    if (!from || !to || b === 'Club') continue;
    const [base, tip] = radii(b);
    const color = b === 'UprBody' ? TORSO : BODY;
    const limb = mesh(object, a + '-' + b, new THREE.CylinderGeometry(tip, base, 1, 24), color);
    const joint = b === 'Head' ? null : mesh(object, b, new THREE.SphereGeometry(tip, 20, 14), color);
    if (b === 'UprBody') joint.scale.z = 0.38;
    if (b.endsWith('Foot')) joint.scale.set(2.2, 1.25, 1);
    if (b[0] in SIDE) sides.push({ limb, joint, side: b[0] });
    updates.push((frame) => {
      limb.visible = false;
      if (joint) {
        if (b === 'UprBody') joint.quaternion.identity();
        joint.visible = Boolean(to.valid[frame]);
        if (joint.visible) joint.position.fromArray(to.positions, 3 * frame);
      }
      if (!from.valid[frame] || !to.valid[frame]) return;
      start.fromArray(from.positions, 3 * frame);
      delta.fromArray(to.positions, 3 * frame).sub(start);
      const length = delta.length();
      if (length < 1e-6) return;
      limb.visible = true;
      limb.scale.y = length;
      limb.position.copy(start).addScaledVector(delta, 0.5);
      limb.quaternion.setFromUnitVectors(up, delta.normalize());
      if (b === 'UprBody') joint.quaternion.setFromUnitVectors(start.set(0, 0, 1), delta);
    });
  }

  return {
    object,
    show(frame) { for (const update of updates) update(frame); },
    setBackdrop({ lighting, fairway }) {
      key.intensity = lighting.sunIntensity;
      fill.intensity = lighting.hemisphereIntensity;
      ground.visible = !fairway.visible;
    },
    layers(distal) {
      for (const mesh of object.children) {
        if (!mesh.isMesh || mesh === ground || mesh.name === 'Head') continue;
        const item = mesh.name.split('-').at(-1);
        const color = distal ? (distal.has(item) ? 0xffb358 : 0x53dac8) : (item === 'UprBody' ? TORSO : BODY);
        mesh.material.color.setHex(color);
        mesh.material.emissive.setHex(distal ? color : 0).multiplyScalar(0.13);
      }
    },
    tint(enabled) {
      for (const { limb, joint, side } of sides) {
        const color = enabled ? SIDE[side] : BODY;
        limb.material.color.setHex(color);
        joint.material.color.setHex(color);
      }
    },
    dispose() {
      key.shadow.map?.dispose();
      object.traverse((child) => {
        child.geometry?.dispose();
        child.material?.dispose();
      });
    },
  };
}
