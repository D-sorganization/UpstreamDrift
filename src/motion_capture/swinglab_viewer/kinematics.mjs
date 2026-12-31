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
export const DRIVER_SLIDES = Object.freeze(['TranslationInputX', 'TranslationInputY', 'TranslationInputZ']);

function compileJoint({ name, unit, reference, axis, anchor }, names) {
  requireGeometry(typeof name === 'string' && name && !names.has(name));
  requireGeometry(unit === (DRIVER_SLIDES.includes(name) ? 'm' : 'rad'));
  requireGeometry(Number.isFinite(reference) && unitVector(axis, 3));
  const index = names.size;
  names.add(name);
  const pivot = translation(anchor), back = pivot.clone().invert(), move = new THREE.Matrix4();
  const direction = new THREE.Vector3(...axis), origin = new THREE.Vector3(...anchor);
  return (world, q, axes, pivots) => {
    // Capture each instantaneous world axis before applying this joint.
    axes[index].copy(direction).transformDirection(world);
    pivots[index].copy(origin).applyMatrix4(world);
    const delta = q[index] - reference;
    if (unit === 'm') {
      world.multiply(move.makeTranslation(axis[0] * delta, axis[1] * delta, axis[2] * delta));
    } else {
      world.multiply(pivot).multiply(move.makeRotationAxis(direction, delta)).multiply(back);
    }
  };
}

/**
 * Verify the exact UTF-8 export before parsing. The caller supplies an independent SHA-256 pin.
 * Returned solver accepts named native positions (m, rad) and returns column-major world matrices.
 */
export async function loadKinematics(raw, expectedHash) {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(raw));
  const hex = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
  if (hex !== expectedHash) throw new Error('Kinematic manifest hash mismatch');
  const doc = JSON.parse(raw);
  requireGeometry(doc?.schema === 'swinglab-kinematics/1' && doc.model === 'full_body_skinned_flex_v2');
  requireGeometry(typeof doc.source_sha256 === 'string' && /^[0-9a-f]{64}$/.test(doc.source_sha256));
  requireGeometry(Array.isArray(doc.bodies));
  const names = new Set(), bodyNames = new Set();
  const tree = doc.bodies.map((body, index) => {
    const { parent, name, joints } = body;
    requireGeometry(Number.isInteger(parent) && parent >= 0 && parent <= index);
    requireGeometry(typeof name === 'string' && name && !bodyNames.has(name) && Array.isArray(joints));
    bodyNames.add(name);
    return { parent, name, local: placement(body), apply: joints.map((joint) => compileJoint(joint, names)) };
  });
  requireGeometry(names.size === 52 && DRIVER_SLIDES.every((name) => names.has(name)));
  requireGeometry(doc.frames?.Grip && doc.frames.Clubhead);
  const sites = Object.entries(doc.frames).map(([name, site]) => {
    requireGeometry(Number.isInteger(site.body) && site.body > 0 && site.body <= tree.length);
    return { name, body: site.body, local: placement(site) };
  });

  const world = [new THREE.Matrix4()], bodies = Object.create(null), frames = Object.create(null);
  const keys = Array.from(names), q = new Float64Array(keys.length);
  const axes = keys.map(() => new THREE.Vector3()), pivots = keys.map(() => new THREE.Vector3());
  for (const node of tree) {
    const transform = new THREE.Matrix4();
    world.push(transform);
    bodies[node.name] = transform.elements;
  }
  for (const site of sites) {
    site.result = new THREE.Matrix4();
    frames[site.name] = site.result.elements;
  }
  const workspace = { bodies, frames, axes, pivots };

  // Borrowed until the next call. Input is always in manifest order.
  function inPlace(values) {
    if (values?.length !== keys.length) throw new Error('Incomplete pose');
    for (let i = 0; i < keys.length; i++) {
      if (!Number.isFinite(values[i])) throw new Error('Invalid pose coordinate');
    }
    for (let i = 0; i < tree.length; i++) {
      const node = tree[i], transform = world[i + 1];
      transform.multiplyMatrices(world[node.parent], node.local);
      for (let j = 0; j < node.apply.length; j++) node.apply[j](transform, values, axes, pivots);
    }
    for (let i = 0; i < sites.length; i++) {
      const site = sites[i];
      site.result.multiplyMatrices(world[site.body], site.local);
    }
    return workspace;
  }

  function solve(pose) {
    if (!pose || Object.keys(pose).length !== names.size) throw new Error('Incomplete pose');
    for (let i = 0; i < keys.length; i++) {
      const name = keys[i];
      if (!Object.hasOwn(pose, name) || !Number.isFinite(pose[name])) throw new Error('Invalid pose coordinate');
      q[i] = pose[name];
    }
    inPlace(q);
    const snapshot = table => Object.fromEntries(Object.keys(table).map(k => [k, table[k].slice()]));
    return { bodies: snapshot(bodies), frames: snapshot(frames) };
  }
  solve.inPlace = inPlace;
  return solve;
}
