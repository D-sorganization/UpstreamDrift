import * as THREE from 'three';

export type Vec3 = readonly [number, number, number];
export type MacKenzieComponent = 'F_s' | 'F_t' | 'F_n';
export type MacKenzieArrowState = 'active' | 'zero' | 'invalid';
export type IspReadoutStatus = 'valid' | 'invalid_gap';

export interface MacKenzieForceData { f_shaft_n: number; f_tangent_n: number; f_normal_n: number; elevation_deg: number; }

export interface IspDynamicFrame {
  t_s: number;
  hub_m: Vec3;
  head_m: Vec3;
  shaft_s: Vec3;
  tangent_t: Vec3;
  normal_n: Vec3;
  valid: boolean;
  degeneracy_flags: string[];
  mackenzie_force: MacKenzieForceData | null;
  omega_plane_rad_s: Vec3 | null;
  inclination_rate_deg_s: number | null;
}

export interface IspDynamicSceneData {
  schema_version: 'isp_scene.v1' | string;
  coordinate_frame: 'world_z_up' | string;
  units?: Record<string, string>;
  fsp?: { origin_m: Vec3; normal_n: Vec3; in_plane_x: Vec3; in_plane_y: Vec3; rmse_m: number } | null;
  frames: IspDynamicFrame[];
  metadata?: Record<string, unknown>;
}

export interface DynamicRibbonSegment { geometry: THREE.BufferGeometry; frameIndices: number[]; }

export interface MacKenzieArrowSpec {
  component: MacKenzieComponent; label: string; anchor: THREE.Vector3; direction: THREE.Vector3; tip: THREE.Vector3;
  signedForceN: number; magnitudeN: number; lengthM: number; clamped: boolean; sign: -1 | 0 | 1; state: MacKenzieArrowState; color: string;
}

export interface IspReadoutState {
  t_s: string; f_s: string; f_t: string; f_n: string; elevation_deg: string; omega_norm: string; inclination_rate_deg_s: string;
  status: IspReadoutStatus; degeneracyFlags: string[];
  values: Record<'t_s' | 'f_s' | 'f_t' | 'f_n' | 'elevation_deg' | 'omega_norm' | 'inclination_rate_deg_s', number | null>;
}

export const DEFAULT_MAX_GAP_S = 0.05;
const EPS = 1e-9;

export function isFiniteVec3(v: Vec3 | null | undefined): v is Vec3 {
  return Array.isArray(v) && v.length === 3 && v.every((n) => Number.isFinite(n));
}

/** Convert right-handed Z-up [x, y, z] into Three.js right-handed Y-up (x, z, -y). */
export function vec3ToThreeYUp(vec: Vec3): THREE.Vector3 {
  return new THREE.Vector3(vec[0], vec[2], -vec[1]);
}

/** Quaternion rotating +Y (0, 1, 0) onto dir, handling antiparallel -Y cleanly. */
export function alignPlusYTo(dir: THREE.Vector3): THREE.Quaternion {
  const quat = new THREE.Quaternion();
  if (dir.lengthSq() < 1e-12) return quat;
  const unit = dir.clone().normalize();
  return unit.y < -0.9999999 ? quat.setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI) : quat.setFromUnitVectors(new THREE.Vector3(0, 1, 0), unit);
}

function resolveCrossAxis(frame: IspDynamicFrame): THREE.Vector3 {
  const n = vec3ToThreeYUp(frame.normal_n);
  if (n.lengthSq() > 1e-12) return n.normalize();
  const t = vec3ToThreeYUp(frame.tangent_t);
  return t.lengthSq() > 1e-12 ? t.normalize() : new THREE.Vector3(0, 0, 1);
}

function buildRibbonBufferGeometry(frames: readonly IspDynamicFrame[], frameIndices: number[], halfWidthM: number): THREE.BufferGeometry {
  const rows: Array<{ left: THREE.Vector3; right: THREE.Vector3; u: number }> = [];
  if (frameIndices.length === 1) {
    const f = frames[frameIndices[0]];
    const c = vec3ToThreeYUp(f.head_m);
    const cross = resolveCrossAxis(f).multiplyScalar(halfWidthM);
    const t = vec3ToThreeYUp(f.tangent_t);
    const step = (t.lengthSq() > 1e-12 ? t.normalize() : new THREE.Vector3(1, 0, 0)).multiplyScalar(halfWidthM * 0.25);
    rows.push({ left: c.clone().sub(step).sub(cross), right: c.clone().sub(step).add(cross), u: 0 }, { left: c.clone().add(step).sub(cross), right: c.clone().add(step).add(cross), u: 1 });
  } else {
    const denom = frameIndices.length - 1;
    frameIndices.forEach((idx, stepIdx) => {
      const f = frames[idx], c = vec3ToThreeYUp(f.head_m), cross = resolveCrossAxis(f).multiplyScalar(halfWidthM);
      rows.push({ left: c.clone().sub(cross), right: c.clone().add(cross), u: stepIdx / denom });
    });
  }
  const positions = new Float32Array(rows.length * 6);
  const uvs = new Float32Array(rows.length * 4);
  const indices: number[] = [];
  rows.forEach((r, i) => {
    positions.set([r.left.x, r.left.y, r.left.z, r.right.x, r.right.y, r.right.z], i * 6);
    uvs.set([r.u, 0, r.u, 1], i * 4);
    if (i < rows.length - 1) indices.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 2, i * 2 + 1, i * 2 + 3);
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

/** Build dynamic ISP ribbon segments split cleanly on invalid frames or dt > maxGapS. */
export function buildDynamicRibbonSegments(
  frames: readonly IspDynamicFrame[],
  options: { maxGapS?: number; halfWidthM?: number } = {},
): DynamicRibbonSegment[] {
  const maxGapS = options.maxGapS ?? DEFAULT_MAX_GAP_S;
  const halfWidthM = options.halfWidthM ?? 0.06;
  const runs: number[][] = [];
  let current: number[] = [];
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const usable = f.valid && Number.isFinite(f.t_s) && isFiniteVec3(f.head_m) && isFiniteVec3(f.tangent_t) && isFiniteVec3(f.normal_n);
    if (!usable) {
      if (current.length > 0) runs.push(current);
      current = [];
      continue;
    }
    if (current.length > 0) {
      const dt = f.t_s - frames[current[current.length - 1]].t_s;
      if (!Number.isFinite(dt) || dt <= 0 || dt > maxGapS) {
        runs.push(current);
        current = [i];
        continue;
      }
    }
    current.push(i);
  }
  if (current.length > 0) runs.push(current);
  return runs.map((frameIndices) => ({ geometry: buildRibbonBufferGeometry(frames, frameIndices, halfWidthM), frameIndices }));
}

const ARROW_DEFS: ReadonlyArray<{ component: MacKenzieComponent; axisKey: 'shaft_s' | 'tangent_t' | 'normal_n'; forceKey: keyof MacKenzieForceData; color: string }> = [
  { component: 'F_s', axisKey: 'shaft_s', forceKey: 'f_shaft_n', color: '#38bdf8' },
  { component: 'F_t', axisKey: 'tangent_t', forceKey: 'f_tangent_n', color: '#22c55e' },
  { component: 'F_n', axisKey: 'normal_n', forceKey: 'f_normal_n', color: '#f97316' },
];

/** Build 3 signed MacKenzie force arrow specs anchored at hub h along shaft_s, tangent_t, normal_n. */
export function buildMacKenzieArrowSpecs(
  frame: IspDynamicFrame | null | undefined,
  options: { scaleMPerN?: number; maxLengthM?: number } = {},
): MacKenzieArrowSpec[] {
  const scaleMPerN = options.scaleMPerN ?? 0.004;
  const maxLengthM = options.maxLengthM ?? 0.6;
  const anchor = frame && isFiniteVec3(frame.hub_m) ? vec3ToThreeYUp(frame.hub_m) : new THREE.Vector3();

  return ARROW_DEFS.map(({ component, axisKey, forceKey, color }) => {
    const rawAxis = frame?.[axisKey];
    const axisVec = isFiniteVec3(rawAxis) ? vec3ToThreeYUp(rawAxis) : new THREE.Vector3();
    const axisValid = axisVec.lengthSq() > 1e-12;
    const rawForce = frame?.mackenzie_force?.[forceKey];
    const ok = Boolean(frame && frame.valid && frame.mackenzie_force && isFiniteVec3(frame.hub_m) && axisValid && Number.isFinite(rawForce));
    if (!ok || rawForce === undefined) {
      return {
        component, label: component, anchor: anchor.clone(), direction: axisValid ? axisVec.normalize() : new THREE.Vector3(0, 1, 0),
        tip: anchor.clone(), signedForceN: 0, magnitudeN: 0, lengthM: 0, clamped: false, sign: 0, state: 'invalid', color,
      };
    }
    const unitAxis = axisVec.normalize();
    if (Math.abs(rawForce) <= EPS) {
      return {
        component, label: component, anchor: anchor.clone(), direction: unitAxis, tip: anchor.clone(),
        signedForceN: 0, magnitudeN: 0, lengthM: 0, clamped: false, sign: 0, state: 'zero', color,
      };
    }
    const sign: -1 | 1 = rawForce < 0 ? -1 : 1;
    const direction = unitAxis.multiplyScalar(sign);
    const magnitudeN = Math.abs(rawForce);
    const rawLength = magnitudeN * scaleMPerN;
    const lengthM = Math.min(rawLength, maxLengthM);
    return {
      component, label: component, anchor: anchor.clone(), direction, tip: anchor.clone().addScaledVector(direction, lengthM),
      signedForceN: rawForce, magnitudeN, lengthM, clamped: rawLength > maxLengthM, sign, state: 'active', color,
    };
  });
}

const fmt = (val: number | null | undefined, digits: number): string =>
  val !== null && val !== undefined && Number.isFinite(val) ? val.toFixed(digits) : '--';

/** Format synchronized ISP force, kinematics, and validity/gap status for the HUD panel. */
export function formatIspReadout(
  frame: IspDynamicFrame | null | undefined,
  maxGapS = DEFAULT_MAX_GAP_S,
  prevFrame?: IspDynamicFrame | null,
): IspReadoutState {
  const dt = frame && prevFrame && Number.isFinite(frame.t_s) && Number.isFinite(prevFrame.t_s) ? frame.t_s - prevFrame.t_s : null;
  const isValid = Boolean(
    frame && frame.valid && Number.isFinite(frame.t_s) && !frame.degeneracy_flags.includes('time_gap') && (dt === null || (dt > 0 && dt <= maxGapS)),
  );
  const mf = isValid ? frame?.mackenzie_force ?? null : null;
  const omega = isValid && isFiniteVec3(frame?.omega_plane_rad_s) ? frame.omega_plane_rad_s : null;
  const omegaNorm = omega ? Math.hypot(omega[0], omega[1], omega[2]) : null;
  const incRate = isValid && frame?.inclination_rate_deg_s !== undefined ? frame.inclination_rate_deg_s : null;
  const tVal = frame && Number.isFinite(frame.t_s) ? frame.t_s : null;

  return {
    t_s: fmt(tVal, 3), f_s: fmt(mf?.f_shaft_n, 1), f_t: fmt(mf?.f_tangent_n, 1), f_n: fmt(mf?.f_normal_n, 1),
    elevation_deg: fmt(mf?.elevation_deg, 1), omega_norm: fmt(omegaNorm, 2), inclination_rate_deg_s: fmt(incRate, 1),
    status: isValid ? 'valid' : 'invalid_gap',
    degeneracyFlags: frame?.degeneracy_flags ?? [],
    values: {
      t_s: tVal, f_s: mf?.f_shaft_n ?? null, f_t: mf?.f_tangent_n ?? null, f_n: mf?.f_normal_n ?? null,
      elevation_deg: mf?.elevation_deg ?? null, omega_norm: omegaNorm, inclination_rate_deg_s: incRate,
    },
  };
}
