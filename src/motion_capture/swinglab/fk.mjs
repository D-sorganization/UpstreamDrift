/** Zero-dependency browser JS forward kinematics matching MuJoCo mj_kinematics (#17966). */
export const MANIFEST_SCHEMA_VERSION = 'swinglab-kinematic-manifest-v1';
const SHA256_RE = /^[0-9a-f]{64}$/;
const assertVec = (v, n, lbl) => {
  if (!Array.isArray(v) || v.length !== n || !v.every((x) => typeof x === 'number' && Number.isFinite(x))) throw new RangeError(`${lbl} len ${n}`);
};
const assertInt = (v, lo, hi, lbl) => { if (!Number.isInteger(v) || v < lo || v >= hi) throw new RangeError(`Invalid ${lbl}.`); };
function quatMulNorm(aw, ax, ay, az, bw, bx, by, bz, out, off) {
  const w = aw * bw - ax * bx - ay * by - az * bz, x = aw * bx + ax * bw + ay * bz - az * by;
  const y = aw * by - ax * bz + ay * bw + az * bx, z = aw * bz + ax * by - ay * bx + az * bw;
  const inv = 1 / Math.hypot(w, x, y, z);
  out[off] = w * inv; out[off + 1] = x * inv; out[off + 2] = y * inv; out[off + 3] = z * inv;
}
function quatToMat(w, x, y, z, out, off) {
  const xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z;
  out[off] = 1 - 2 * (yy + zz); out[off + 1] = 2 * (xy - wz); out[off + 2] = 2 * (xz + wy);
  out[off + 3] = 2 * (xy + wz); out[off + 4] = 1 - 2 * (xx + zz); out[off + 5] = 2 * (yz - wx);
  out[off + 6] = 2 * (xz - wy); out[off + 7] = 2 * (yz + wx); out[off + 8] = 1 - 2 * (xx + yy);
}
function addRotated(base, bOff, mat, mOff, lx, ly, lz, scale, out, oOff) {
  out[oOff] = base[bOff] + (mat[mOff] * lx + mat[mOff + 1] * ly + mat[mOff + 2] * lz) * scale;
  out[oOff + 1] = base[bOff + 1] + (mat[mOff + 3] * lx + mat[mOff + 4] * ly + mat[mOff + 5] * lz) * scale;
  out[oOff + 2] = base[bOff + 2] + (mat[mOff + 6] * lx + mat[mOff + 7] * ly + mat[mOff + 8] * lz) * scale;
}
/** Fail-closed structural and hash-pin precondition check for a kinematic manifest. */
export function validateManifest(manifest, { expectedHash } = {}) {
  if (!manifest || typeof manifest !== 'object') throw new TypeError('Manifest must be an object.');
  if (manifest.schema_version !== MANIFEST_SCHEMA_VERSION) throw new RangeError('Unsupported manifest schema_version.');
  if (typeof manifest.manifest_hash !== 'string' || !SHA256_RE.test(manifest.manifest_hash)) throw new RangeError('Invalid manifest_hash.');
  if (expectedHash !== undefined && manifest.manifest_hash !== expectedHash) throw new RangeError('Manifest hash mismatch.');
  const { bodies, joints, sites, coordinate_order: coords, nq } = manifest;
  if (!Array.isArray(bodies) || !bodies.length || bodies[0]?.name !== 'world') throw new RangeError('Bodies must start with world.');
  if (![joints, sites, coords].every(Array.isArray) || nq !== coords.length || nq !== joints.length) throw new RangeError('Manifest size mismatch.');
  bodies.forEach((b, i) => {
    if (i === 0 ? b.parent_index !== -1 : (!Number.isInteger(b.parent_index) || b.parent_index < 0 || b.parent_index >= i)) throw new RangeError(`Bad body ${i}`);
    assertVec(b.pos, 3, `bodies[${i}].pos`); assertVec(b.quat, 4, `bodies[${i}].quat`);
  });
  joints.forEach((jt, j) => {
    assertInt(jt.body_index, 1, bodies.length, `joint ${j} body`); assertInt(jt.qpos_index, 0, nq, `joint ${j} qpos`);
    if (jt.type !== 'slide' && jt.type !== 'hinge') throw new RangeError(`Unsupported joint type ${String(jt.type)}.`);
    assertVec(jt.axis, 3, `joints[${j}].axis`); assertVec(jt.pos, 3, `joints[${j}].pos`);
  });
  sites.forEach((st, s) => { assertInt(st.body_index, 0, bodies.length, `site ${s}`); assertVec(st.pos, 3, `sites[${s}].pos`); assertVec(st.quat, 4, `sites[${s}].quat`); });
}
/** Pre-allocate typed buffers and lookup tables for zero-allocation FK evaluation. */
export function createFkWorkspace(manifest) {
  validateManifest(manifest);
  const nb = manifest.bodies.length, ns = manifest.sites.length;
  const bodyIndex = Object.create(null), siteIndex = Object.create(null), coordIndex = Object.create(null);
  const bodyJoints = Array.from({ length: nb }, () => []);
  manifest.bodies.forEach((b, i) => { bodyIndex[b.name] = i; });
  manifest.sites.forEach((s, i) => { siteIndex[s.name] = i; });
  manifest.coordinate_order.forEach((c, i) => { coordIndex[c] = i; });
  for (const jt of manifest.joints) bodyJoints[jt.body_index].push(jt);
  return {
    manifestHash: manifest.manifest_hash, qBuffer: new Float64Array(manifest.nq), pivot: new Float64Array(3),
    bodyPos: new Float64Array(nb * 3), bodyQuat: new Float64Array(nb * 4), bodyMat: new Float64Array(nb * 9),
    sitePos: new Float64Array(ns * 3), siteQuat: new Float64Array(ns * 4), siteMat: new Float64Array(ns * 9),
    bodyIndex, siteIndex, coordIndex, bodyJoints,
  };
}
function packQpos(manifest, qpos, ws) {
  const qBuf = ws.qBuffer, nq = manifest.nq;
  if (Array.isArray(qpos) || ArrayBuffer.isView(qpos)) {
    if (qpos.length !== nq) throw new RangeError(`Expected qpos length ${nq}, got ${qpos.length}.`);
    for (let i = 0; i < nq; i++) { const v = Number(qpos[i]); if (!Number.isFinite(v)) throw new RangeError(`Non-finite qpos[${i}].`); qBuf[i] = v; }
    return qBuf;
  }
  if (!qpos || typeof qpos !== 'object') throw new TypeError('qpos must be an array, TypedArray, or coordinate map.');
  qBuf.fill(0);
  for (const key of Object.keys(qpos)) {
    const idx = ws.coordIndex[key]; if (idx === undefined) throw new RangeError(`Unknown coordinate '${key}'.`);
    const v = Number(qpos[key]); if (!Number.isFinite(v)) throw new RangeError(`Non-finite coordinate '${key}'.`);
    qBuf[idx] = v;
  }
  return qBuf;
}
/** Evaluate forward kinematics in place, writing world body and site poses into workspace. */
export function computeForwardKinematics(manifest, qpos, workspace = createFkWorkspace(manifest)) {
  if (workspace.manifestHash !== manifest.manifest_hash) throw new RangeError('Workspace does not match manifest_hash.');
  const q = packQpos(manifest, qpos, workspace);
  const { bodyPos: bPos, bodyQuat: bQuat, bodyMat: bMat, sitePos: sPos, siteQuat: sQuat, siteMat: sMat, pivot, bodyJoints } = workspace;
  bPos.fill(0, 0, 3); bQuat.set([1, 0, 0, 0], 0); bMat.set([1, 0, 0, 0, 1, 0, 0, 0, 1], 0);
  for (let i = 1; i < manifest.bodies.length; i++) {
    const body = manifest.bodies[i], p = body.parent_index, p3 = p * 3, p4 = p * 4, p9 = p * 9, b3 = i * 3, b4 = i * 4, b9 = i * 9;
    addRotated(bPos, p3, bMat, p9, body.pos[0], body.pos[1], body.pos[2], 1, bPos, b3);
    quatMulNorm(bQuat[p4], bQuat[p4 + 1], bQuat[p4 + 2], bQuat[p4 + 3], body.quat[0], body.quat[1], body.quat[2], body.quat[3], bQuat, b4);
    quatToMat(bQuat[b4], bQuat[b4 + 1], bQuat[b4 + 2], bQuat[b4 + 3], bMat, b9);
    for (const jt of bodyJoints[i]) {
      const val = q[jt.qpos_index], [ax, ay, az] = jt.axis;
      if (jt.type === 'slide') { addRotated(bPos, b3, bMat, b9, ax, ay, az, val, bPos, b3); continue; }
      const [jx, jy, jz] = jt.pos, hasPivot = jx !== 0 || jy !== 0 || jz !== 0;
      if (hasPivot) addRotated(bPos, b3, bMat, b9, jx, jy, jz, 1, pivot, 0);
      const half = 0.5 * val, s = Math.sin(half), c = Math.cos(half);
      quatMulNorm(bQuat[b4], bQuat[b4 + 1], bQuat[b4 + 2], bQuat[b4 + 3], c, ax * s, ay * s, az * s, bQuat, b4);
      quatToMat(bQuat[b4], bQuat[b4 + 1], bQuat[b4 + 2], bQuat[b4 + 3], bMat, b9);
      if (hasPivot) addRotated(pivot, 0, bMat, b9, jx, jy, jz, -1, bPos, b3);
    }
  }
  for (let s = 0; s < manifest.sites.length; s++) {
    const st = manifest.sites[s], b = st.body_index, b3 = b * 3, b4 = b * 4, b9 = b * 9, s3 = s * 3, s4 = s * 4, s9 = s * 9;
    addRotated(bPos, b3, bMat, b9, st.pos[0], st.pos[1], st.pos[2], 1, sPos, s3);
    quatMulNorm(bQuat[b4], bQuat[b4 + 1], bQuat[b4 + 2], bQuat[b4 + 3], st.quat[0], st.quat[1], st.quat[2], st.quat[3], sQuat, s4);
    quatToMat(sQuat[s4], sQuat[s4 + 1], sQuat[s4 + 2], sQuat[s4 + 3], sMat, s9);
  }
  return workspace;
}
