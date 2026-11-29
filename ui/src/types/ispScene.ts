import * as THREE from 'three';

export const ISP_SCENE_SCHEMA_VERSION = 'isp_scene.v1' as const;
export const ISP_COORDINATE_FRAME = 'world_z_up' as const;
export type IspCoordinateFrame = typeof ISP_COORDINATE_FRAME;
export type Vec3 = [number, number, number];

const BASIS_TOL = 1e-4;
const DEFAULT_UNITS: Record<string, string> = {
  length: 'm', time: 's', force: 'N', angle: 'deg', angular_velocity: 'rad/s',
};

export interface MacKenzieForceV1 {
  f_shaft_n: number; f_tangent_n: number; f_normal_n: number; elevation_deg: number;
}

export interface IspSceneFrameV1 {
  t_s: number;
  hub_m: Vec3; head_m: Vec3; shaft_s: Vec3; tangent_t: Vec3; normal_n: Vec3;
  valid: boolean;
  degeneracy_flags: string[];
  mackenzie_force: MacKenzieForceV1 | null;
  omega_plane_rad_s: Vec3 | null;
  inclination_rate_deg_s: number | null;
}

export interface FspOverlayV1 {
  origin_m: Vec3; normal_n: Vec3; in_plane_x: Vec3; in_plane_y: Vec3; rmse_m: number;
}

export interface IspSceneV1 {
  schema_version: typeof ISP_SCENE_SCHEMA_VERSION;
  coordinate_frame: IspCoordinateFrame;
  units: Record<string, string>;
  frames: IspSceneFrameV1[];
  fsp: FspOverlayV1 | null;
  metadata: Record<string, unknown>;
}

/** Right-handed world Z-up `[x, y, z]` -> Three.js Y-up `(x, z, -y)` (`det = +1`). */
export function zUpToThreeYUp([x, y, z]: readonly [number, number, number]): THREE.Vector3 {
  return new THREE.Vector3(x === 0 ? 0 : x, z === 0 ? 0 : z, y === 0 ? 0 : -y);
}

/** Convert three world Z-up basis vectors into a Three.js 4x4 basis matrix. */
export function worldBasisToThreeMatrix(u: Vec3, v: Vec3, w: Vec3): THREE.Matrix4 {
  return new THREE.Matrix4().makeBasis(zUpToThreeYUp(u), zUpToThreeYUp(v), zUpToThreeYUp(w));
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v);
const dot3 = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function asFinite(v: unknown, name: string): number {
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error(`${name} must be finite`);
  return v;
}

function asVec3(v: unknown, name: string): Vec3 {
  if (!Array.isArray(v) || v.length !== 3) throw new Error(`${name} must be a 3-tuple`);
  return [asFinite(v[0], name), asFinite(v[1], name), asFinite(v[2], name)];
}

function validateBasis(vecs: readonly [Vec3, Vec3, Vec3], names: readonly [string, string, string]): void {
  for (let i = 0; i < 3; i += 1) {
    const norm = Math.sqrt(dot3(vecs[i], vecs[i]));
    if (!Number.isFinite(norm) || Math.abs(norm - 1) > BASIS_TOL) throw new Error(`${names[i]} must be unit length (norm=${norm})`);
  }
  for (const [i, j] of [[0, 1], [0, 2], [1, 2]] as const) {
    const d = dot3(vecs[i], vecs[j]);
    if (!Number.isFinite(d) || Math.abs(d) > BASIS_TOL) throw new Error(`${names[i]} and ${names[j]} must be orthogonal (dot=${d})`);
  }
}

function parseFrame(raw: unknown, i: number): IspSceneFrameV1 {
  if (!isRecord(raw) || typeof raw.valid !== 'boolean') throw new Error(`frames[${i}] must be an object with boolean valid`);
  const shaft_s = asVec3(raw.shaft_s, `frames[${i}].shaft_s`);
  const tangent_t = asVec3(raw.tangent_t, `frames[${i}].tangent_t`);
  const normal_n = asVec3(raw.normal_n, `frames[${i}].normal_n`);
  if (raw.valid) validateBasis([shaft_s, tangent_t, normal_n], ['shaft_s', 'tangent_t', 'normal_n']);
  const flags = raw.degeneracy_flags ?? [];
  if (!Array.isArray(flags) || flags.some((f) => typeof f !== 'string')) throw new Error(`frames[${i}].degeneracy_flags must be strings`);
  let mackenzie_force: MacKenzieForceV1 | null = null;
  if (raw.mackenzie_force != null) {
    if (!isRecord(raw.mackenzie_force)) throw new Error('mackenzie_force must be an object');
    mackenzie_force = {
      f_shaft_n: asFinite(raw.mackenzie_force.f_shaft_n, 'f_shaft_n'),
      f_tangent_n: asFinite(raw.mackenzie_force.f_tangent_n, 'f_tangent_n'),
      f_normal_n: asFinite(raw.mackenzie_force.f_normal_n, 'f_normal_n'),
      elevation_deg: asFinite(raw.mackenzie_force.elevation_deg, 'elevation_deg'),
    };
  }
  return {
    t_s: asFinite(raw.t_s, `frames[${i}].t_s`),
    hub_m: asVec3(raw.hub_m, `frames[${i}].hub_m`),
    head_m: asVec3(raw.head_m, `frames[${i}].head_m`),
    shaft_s, tangent_t, normal_n,
    valid: raw.valid,
    degeneracy_flags: [...flags],
    mackenzie_force,
    omega_plane_rad_s: raw.omega_plane_rad_s == null ? null : asVec3(raw.omega_plane_rad_s, 'omega_plane_rad_s'),
    inclination_rate_deg_s: raw.inclination_rate_deg_s == null ? null : asFinite(raw.inclination_rate_deg_s, 'inclination_rate_deg_s'),
  };
}

function parseFsp(raw: unknown): FspOverlayV1 {
  if (!isRecord(raw)) throw new Error('fsp must be an object');
  const in_plane_x = asVec3(raw.in_plane_x, 'fsp.in_plane_x');
  const in_plane_y = asVec3(raw.in_plane_y, 'fsp.in_plane_y');
  const normal_n = asVec3(raw.normal_n, 'fsp.normal_n');
  const rmse_m = asFinite(raw.rmse_m, 'fsp.rmse_m');
  if (rmse_m < 0) throw new Error('fsp.rmse_m must be non-negative');
  validateBasis([in_plane_x, in_plane_y, normal_n], ['in_plane_x', 'in_plane_y', 'normal_n']);
  return { origin_m: asVec3(raw.origin_m, 'fsp.origin_m'), normal_n, in_plane_x, in_plane_y, rmse_m };
}

/** Validate and parse an unknown JSON payload into an `IspSceneV1`. */
export function parseIspSceneV1(raw: unknown): IspSceneV1 {
  if (!isRecord(raw)) throw new Error('ISP scene payload must be an object');
  if (raw.schema_version !== ISP_SCENE_SCHEMA_VERSION) throw new Error(`Unsupported schema_version: ${String(raw.schema_version)}`);
  if (raw.coordinate_frame !== ISP_COORDINATE_FRAME) throw new Error(`Unsupported coordinate_frame: ${String(raw.coordinate_frame)}`);
  if (!Array.isArray(raw.frames)) throw new Error('frames must be an array');
  const frames = raw.frames.map((item, idx) => parseFrame(item, idx));
  for (let i = 1; i < frames.length; i += 1) {
    if (frames[i].t_s <= frames[i - 1].t_s) throw new Error(`Frame timestamps t_s must be strictly monotonic (idx=${i})`);
  }
  const units: Record<string, string> = { ...DEFAULT_UNITS };
  if (raw.units !== undefined) {
    if (!isRecord(raw.units)) throw new Error('units must be an object');
    for (const [k, v] of Object.entries(raw.units)) {
      if (typeof v !== 'string') throw new Error(`units.${k} must be a string`);
      units[k] = v;
    }
  }
  if (raw.metadata !== undefined && !isRecord(raw.metadata)) throw new Error('metadata must be an object');
  return {
    schema_version: ISP_SCENE_SCHEMA_VERSION,
    coordinate_frame: ISP_COORDINATE_FRAME,
    units,
    frames,
    fsp: raw.fsp == null ? null : parseFsp(raw.fsp),
    metadata: raw.metadata ? { ...(raw.metadata as Record<string, unknown>) } : {},
  };
}
