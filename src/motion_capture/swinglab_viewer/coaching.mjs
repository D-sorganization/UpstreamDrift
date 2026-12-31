/** World-space snapshots. The frame is retained even when a guide is locked. */
const coachingVector = v => Array.isArray(v) && v.length === 3 && v.every(x => Number.isFinite(x) && Math.abs(x) <= 10000);
const coachingLimit = 1024 * 1024;

export function parseCoaching(text, frames, captureId) {
  const invalid = () => { throw new Error('Invalid coaching session. Check the frame count, coordinates and directions.'); };
  if (typeof text !== 'string' || text.length > coachingLimit) invalid();
  const doc = JSON.parse(text);
  if (doc?.version !== 1 || !Number.isSafeInteger(frames) || frames < 1 || doc.frames !== frames ||
      !captureId || doc.captureId !== captureId ||
      !Array.isArray(doc.entries) || doc.entries.length > 100 || Object.keys(doc).length !== 4) invalid();
  for (const entry of doc.entries) {
    const { kind, at, vector, color, frame, persistent, visible, landmark, text } = entry;
    if (!['pin', 'plane', 'line', 'note'].includes(kind) || Object.keys(entry).length !== 9 ||
        !Number.isInteger(frame) || frame < 0 || frame >= frames ||
        typeof text !== 'string' || text.length > 1000 || typeof visible !== 'boolean' || typeof persistent !== 'boolean' ||
        typeof color !== 'string' || !/^#[a-f0-9]{6}$/i.test(color) ||
        typeof landmark !== 'string' || !/^(?:P(?:[1-9]|10))?$/.test(landmark)) invalid();
    if (kind === 'note' ? at !== null || !text.trim() : !coachingVector(at)) invalid();
    if (kind === 'plane' || kind === 'line') {
      if (!coachingVector(vector) || Math.hypot(...vector) < 1e-8) invalid();
    } else if (vector !== null) invalid();
  }
  return doc;
}

/** Unit normal of the plane holding the shaft and the scene's +X target line. */
export function shaftNormal(shaft) {
  const [x, y, z] = shaft, across = Math.hypot(y, z);
  if (!(across > 1e-6 * Math.hypot(x, y, z))) throw new RangeError('Choose two points that are not in line with the target.');
  return [0, z / across, -y / across];
}

/** Lengthen a segment by its own length beyond both ends. */
export const stretchLine = (at, vector) => ({ at: at.map((x, i) => x - vector[i]), vector: vector.map(x => 3 * x) });

/** Share unit geometries across guides. Scrubbing only changes visibility. */
export function coachingLayer(three, scene) {
  const shapes = new Map(), objects = new Map();
  const z = new three.Vector3(0, 0, 1);
  const build = {
    pin: () => new three.SphereGeometry(0.036, 16, 12),
    line: () => new three.CylinderGeometry(0.007, 0.007, 1, 10).rotateX(Math.PI / 2),
    plane: () => new three.PlaneGeometry(2, 2),
  };
  function add(entry) {
    const { kind, at, vector, color } = entry;
    if (kind === 'note') return;
    if (!shapes.has(kind)) shapes.set(kind, build[kind]());
    const surface = kind === 'plane' ? { side: three.DoubleSide, transparent: true, opacity: 0.32, depthWrite: false } : {};
    const mesh = new three.Mesh(shapes.get(kind), new three.MeshBasicMaterial({ color, ...surface }));
    mesh.position.fromArray(at);
    if (vector) {
      const direction = new three.Vector3().fromArray(vector);
      if (kind === 'line') {
        mesh.position.addScaledVector(direction, 0.5);
        mesh.scale.z = direction.length();
      }
      mesh.quaternion.setFromUnitVectors(z, direction.normalize());
    }
    objects.set(entry, mesh);
    scene.add(mesh);
  }
  function remove(entry) {
    const mesh = objects.get(entry);
    if (!mesh) return;
    scene.remove(mesh);
    mesh.material.dispose();
    objects.delete(entry);
    if (![...objects.keys()].some(e => e.kind === entry.kind)) {
      shapes.delete(entry.kind);
      mesh.geometry.dispose();
    }
  }
  function show(frame) {
    objects.forEach((mesh, entry) => { mesh.visible = entry.visible && (entry.persistent || entry.frame === frame); });
  }
  return { add, remove, show, tint: entry => objects.get(entry)?.material.color.set(entry.color) };
}
