/** Offline reader for the constrained SwingLab export. No external resources. */
import { loadKinematics } from './kinematics.mjs';

export const FIT_WARNING_MM = 25;

export async function avatarDriver(raw, hash) {
  const solve = await loadKinematics(raw, hash);
  const manifest = JSON.parse(raw);
  const joints = manifest.bodies.flatMap(body => body.joints);
  const rest = Object.fromEntries(joints.map(j => [j.name, j.reference]));
  return { solve, hash, manifest, rest, reference: solve(rest) };
}

function checkGlb(condition) {
  if (!condition) throw new Error('Invalid SwingLab GLB');
}

function avatarData(buffer, hash) {
  const view = new DataView(buffer), u32 = i => view.getUint32(i, true);
  checkGlb(view.byteLength >= 28 && view.byteLength <= 16000000 && u32(0) === 0x46546c67 &&
    u32(4) === 2 && u32(8) === view.byteLength && u32(16) === 0x4e4f534a);
  const size = u32(12), start = 28 + size;
  checkGlb(size <= 1000000 && !(size % 4) && start <= view.byteLength &&
    u32(start - 8) === view.byteLength - start && u32(start - 4) === 0x004e4942);
  const doc = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(new Uint8Array(buffer, 20, size)));
  if (!/^[a-f0-9]{64}$/.test(hash) || doc.extras?.manifest_hash !== hash) throw new Error('Avatar manifest hash mismatch');
  checkGlb(doc.asset?.version === '2.0' && doc.buffers?.length === 1 && !doc.buffers[0].uri &&
    doc.buffers[0].byteLength === view.byteLength - start && Array.isArray(doc.nodes) && doc.nodes.length < 256 &&
    Array.isArray(doc.skins) && doc.skins.length > 0 && doc.skins.length <= 32 &&
    Array.isArray(doc.meshes) && doc.meshes.length <= 128 &&
    [doc.extensionsRequired, doc.extensionsUsed].every(list => list?.length === 1 && list[0] === 'KHR_mesh_quantization'));
  // Require the tightly packed layouts emitted by WP7a, including padded signed-byte normals.
  const used = new Set();
  let remaining = view.byteLength - start;
  function read(index, type, component, count) {
    const a = doc.accessors[index], v = doc.bufferViews[a.bufferView];
    const [ArrayType, width] = { 5120: [Int8Array, 4], 5123: [Uint16Array, 4], 5125: [Uint32Array, 1],
      5126: [Float32Array, { VEC3: 3, VEC4: 4, MAT4: 16 }[type]] }[component];
    const bytes = a.count * width * ArrayType.BYTES_PER_ELEMENT;
    checkGlb(a.type === type && a.componentType === component && Number.isSafeInteger(a.count) &&
      a.count > 0 && (!count || a.count === count) && !a.sparse && !a.byteOffset &&
      !used.has(a.bufferView) && v.buffer === 0 && Number.isSafeInteger(v.byteOffset) &&
      v.byteOffset >= 0 && !(v.byteOffset % 4) && v.byteLength === bytes &&
      (component === 5120 ? v.byteStride === 4 && a.normalized : !v.byteStride && !a.normalized) &&
      start + v.byteOffset + bytes <= view.byteLength);
    remaining -= bytes;
    checkGlb(remaining >= 0);
    used.add(a.bufferView);
    const values = new ArrayType(buffer, start + v.byteOffset, a.count * width);
    if (component === 5126) checkGlb(values.every(Number.isFinite));
    return values;
  }
  return { doc, read };
}

/** Local bone matrices are native world poses under an identity parent in this Z-up viewer. */
export function decodeAvatar(buffer, driver) {
  const { doc, read } = avatarData(buffer, driver.hash);
  const object = new THREE.Group(), colors = new Map(), parents = new Map();
  const bones = [null, ...driver.manifest.bodies.map(({ name }, index) => {
    const node = doc.nodes[index + 1], bone = new THREE.Bone();
    checkGlb(node.name === name);
    bone.name = name;
    bone.matrixAutoUpdate = false;
    object.add(bone);
    for (const child of node.children ?? []) {
      checkGlb(!parents.has(child));
      parents.set(child, bone);
    }
    return bone;
  })];

  function makeMesh(geometry, material, attrs, count, skin) {
    checkGlb(Array.isArray(skin.joints) && skin.joints.length < bones.length && skin.joints.every(Number.isInteger));
    const joints = skin.joints.map(i => bones[i]);
    checkGlb(joints.length > 0 && joints.every(Boolean) && new Set(joints).size === joints.length);
    const inverse = read(skin.inverseBindMatrices, 'MAT4', 5126, joints.length);
    const indices = read(attrs.JOINTS_0, 'VEC4', 5123, count);
    const weights = read(attrs.WEIGHTS_0, 'VEC4', 5126, count);
    checkGlb(indices.every(i => i < joints.length) && weights.every(x => x >= 0));
    for (let k = 0; k < weights.length; k += 4) {
      checkGlb(Math.abs(weights[k] + weights[k+1] + weights[k+2] + weights[k+3] - 1) < 1e-5);
    }
    geometry.setAttribute('skinIndex', new THREE.BufferAttribute(indices, 4));
    geometry.setAttribute('skinWeight', new THREE.BufferAttribute(weights, 4));
    const mesh = new THREE.SkinnedMesh(geometry, material);
    const binds = joints.map((_, i) => new THREE.Matrix4().fromArray(inverse, 16 * i));
    mesh.bind(new THREE.Skeleton(joints, binds), new THREE.Matrix4());
    return mesh;
  }

  let skinned = 0;
  for (const [index, node] of doc.nodes.entries()) {
    if (node.mesh === undefined) continue;
    checkGlb(index >= bones.length && Number.isInteger(node.mesh));
    const { primitives } = doc.meshes[node.mesh], [prim] = primitives;
    checkGlb(primitives.length === 1 && (prim.mode ?? 4) === 4);
    const attrs = prim.attributes, xyz = read(attrs.POSITION, 'VEC3', 5126), count = xyz.length / 3;
    const normal = read(attrs.NORMAL, 'VEC3', 5120, count), triangles = read(prim.indices, 'SCALAR', 5125);
    checkGlb(triangles.length % 3 === 0 && triangles.every(i => i < count));
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(xyz, 3));
    geometry.setAttribute('normal', new THREE.InterleavedBufferAttribute(new THREE.InterleavedBuffer(normal, 4), 3, 0, true));
    geometry.setIndex(new THREE.BufferAttribute(triangles, 1));
    const rgba = doc.materials[prim.material].pbrMetallicRoughness.baseColorFactor;
    checkGlb(rgba.length === 4 && rgba.every(x => Number.isFinite(x) && x >= 0 && x <= 1));
    const material = new THREE.MeshStandardMaterial({ color: new THREE.Color().fromArray(rgba).convertLinearToSRGB(),
      side: THREE.DoubleSide, roughness: 0.86, skinning: node.skin !== undefined });
    colors.set(material, material.color.clone());
    let mesh;
    if (node.skin !== undefined) {
      checkGlb(Number.isInteger(node.skin) && !parents.has(index));
      mesh = makeMesh(geometry, material, attrs, count, doc.skins[node.skin]);
      object.add(mesh);
      skinned++;
    } else {
      checkGlb(parents.has(index) && attrs.JOINTS_0 === undefined && attrs.WEIGHTS_0 === undefined);
      mesh = new THREE.Mesh(geometry, material);
      parents.get(index).add(mesh);
    }
    mesh.frustumCulled = false;
    mesh.castShadow = true;
  }
  checkGlb(skinned === doc.skins.length && colors.size === doc.meshes.length);
  return {
    object,
    show({ bodies }, residualMm) {
      for (let i = 1; i < bones.length; i++) {
        const bone = bones[i];
        bone.matrix.fromArray(bodies[bone.name]);
        bone.matrixWorldNeedsUpdate = true;
      }
      const dim = residualMm !== null && residualMm > FIT_WARNING_MM;
      for (const [material, color] of colors) material.color.copy(color).multiplyScalar(dim ? 0.3 : 1);
      return dim;
    },
    dispose() {
      object.traverse(part => {
        part.geometry?.dispose();
        part.material?.dispose();
        part.skeleton?.dispose();
      });
    },
  };
}
