/** Forward kinematics in the native MuJoCo world frame (#17966). */
function requireGeometry(condition) {
  if (!condition) throw new Error('Invalid SwingLab kinematic manifest');
}

function unitVector(values, size) {
  return Array.isArray(values) && values.length === size && values.every(Number.isFinite)
    && Math.abs(Math.hypot(...values) - 1) < 1e-9;
}

function translation(values) {
  requireGeometry(Array.isArray(values) && values.length === 3 && values.every(Number.isFinite));
  return new THREE.Matrix4().makeTranslation(...values);
}

function placement({ pos, quat }) {
  requireGeometry(unitVector(quat, 4));
  const [w, x, y, z] = quat;
  return translation(pos).multiply(new THREE.Matrix4().makeRotationFromQuaternion(new THREE.Quaternion(x, y, z, w)));
}

// The v2 driver's only slides are the three pelvis translations.
const DRIVER_SLIDES = ['TranslationInputX', 'TranslationInputY', 'TranslationInputZ'];

function compileJoint({ name, unit, reference, axis, anchor }, names) {
  requireGeometry(typeof name === 'string' && name && !names.has(name));
  requireGeometry(unit === (DRIVER_SLIDES.includes(name) ? 'm' : 'rad'));
  requireGeometry(Number.isFinite(reference) && unitVector(axis, 3));
  names.add(name);
  const pivot = translation(anchor), back = pivot.clone().invert();
  const direction = new THREE.Vector3(...axis);
  return (world, pose) => {
    const delta = pose[name] - reference;
    if (unit === 'm') {
      world.multiply(translation(axis.map((component) => component * delta)));
    } else {
      const rotation = new THREE.Matrix4().makeRotationAxis(direction, delta);
      world.multiply(pivot).multiply(rotation).multiply(back);
    }
  };
}

/**
 * Verify the exact UTF-8 export before parsing. The caller supplies an independent SHA-256 pin.
 * Returned solver accepts named native positions (m, rad) and returns column-major world matrices.
 */
export async function loadKinematics(raw, expectedHash, {alignCuffs=false}={}) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(raw));
  const hex = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
  if (hex !== expectedHash) throw new Error('Kinematic manifest hash mismatch');
  const doc = JSON.parse(raw);
  requireGeometry(doc?.schema === 'swinglab-kinematics/1' && doc.model === 'full_body_skinned_flex_v2');
  requireGeometry(typeof doc.source_sha256 === 'string' && /^[0-9a-f]{64}$/.test(doc.source_sha256));
  requireGeometry(Array.isArray(doc.bodies));
  if (alignCuffs) {
    for (const key of ['LWInputX','RWInputX']) requireGeometry(unitVector(doc.cuffTurns?.[key],4));
  }
  const names = new Set(), bodyNames = new Set();
  const tree = doc.bodies.map((body, index) => {
    const { parent, name, joints } = body;
    requireGeometry(Number.isInteger(parent) && parent >= 0 && parent <= index);
    requireGeometry(typeof name === 'string' && name && !bodyNames.has(name) && Array.isArray(joints));
    bodyNames.add(name);
    const apply = joints.map((joint) => compileJoint(joint, names));
    const key = joints[0]?.name;
    const turn = alignCuffs && (key==='LWInputX'||key==='RWInputX') && doc.cuffTurns[key];
    if (turn) {
      const correction = placement({ pos: [0, 0, 0], quat: turn });
      apply.push(world => world.multiply(correction));
    }
    return { parent, name, local: placement(body), apply };
  });
  requireGeometry((names.size === 52 || (names.size === 55 && names.has('thoracic_flexion') && names.has('lumbar_flexion'))) && DRIVER_SLIDES.every((name) => names.has(name)));
  requireGeometry(doc.frames?.Grip && doc.frames.Clubhead);
  const sites = Object.entries(doc.frames).map(([name, site]) => {
    requireGeometry(Number.isInteger(site.body) && site.body > 0 && site.body <= tree.length);
    return { name, body: site.body, local: placement(site) };
  });

  return (pose, offsets = {}) => {
    if (!pose || Object.keys(pose).length !== names.size) throw new Error('Incomplete pose');
    for (const name of names) {
      if (!Object.hasOwn(pose, name) || !Number.isFinite(pose[name])) throw new Error('Invalid pose coordinate');
    }
    for (const [name, offset] of Object.entries(offsets)) {
      requireGeometry(bodyNames.has(name) && offset?.isMatrix4 && offset.elements.every(Number.isFinite));
    }
    const world = [new THREE.Matrix4()], bodies = Object.create(null), frames = Object.create(null);
    for (const node of tree) {
      const transform = world[node.parent].clone().multiply(node.local);
      for (const apply of node.apply) apply(transform, pose);
      if (offsets[node.name]) transform.multiply(offsets[node.name]);
      world.push(transform);
      bodies[node.name] = transform.toArray();
    }
    for (const site of sites) frames[site.name] = world[site.body].clone().multiply(site.local).toArray();
    return { bodies, frames };
  };
}
