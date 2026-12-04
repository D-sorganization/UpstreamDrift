import * as THREE from 'three';
import type { ArrowGlyph } from '@/types/glyphs';

export type { ArrowGlyph };
export type Vec3 = readonly [number, number, number];
export type MacKenzieComponent = 'F_s' | 'F_t' | 'F_n';
export type IspReadoutStatus = 'valid' | 'degenerate' | 'invalid_gap';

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
  /**
   * Server-serialized ADR-0052 arrow glyphs for this frame. Scaling, clamping
   * and availability live in the payload — the view renders them as received
   * and computes no force geometry itself (ADR-0052:133-136).
   */
  arrows?: ArrowGlyph[];
}

export interface IspDynamicSceneData {
  schema_version: 'isp_scene.v1' | string;
  coordinate_frame: 'world_z_up' | string;
  sign_convention?: string;
  units?: Record<string, string>;
  fsp?: { origin_m: Vec3; normal_n: Vec3; in_plane_x: Vec3; in_plane_y: Vec3; rmse_m: number } | null;
  frames: IspDynamicFrame[];
  metadata?: Record<string, unknown>;
}

export interface DynamicRibbonSegment { geometry: THREE.BufferGeometry; frameIndices: number[]; }

export interface IspReadoutState {
  t_s: string; f_s: string; f_t: string; f_n: string; elevation_deg: string; omega_norm: string; inclination_rate_deg_s: string;
  status: IspReadoutStatus; degeneracyFlags: string[]; arrowCount: number; clampedCount: number;
  values: Record<'t_s' | 'f_s' | 'f_t' | 'f_n' | 'elevation_deg' | 'omega_norm' | 'inclination_rate_deg_s', number | null>;
}

/**
 * Nominal markerless capture cadence (Hz), mirroring the repo-registered
 * defaults: nominal_fps=30.0 in
 * src/shared/python/pose_estimation/mediapipe_estimator.py and DEFAULT_FPS=30.0
 * in src/shared/python/motion_pipeline/sources/deeplabcut_adapter.py.
 */
export const NOMINAL_CAPTURE_HZ = 30;

/**
 * Ribbon-split tolerance: two nominal frame intervals, tolerating exactly one
 * dropped capture frame. Replaces the free 0.05 s literal, which ordinary
 * 30 fps jitter crossed and shredded the ribbon (#16027 finding 4).
 */
export const DEFAULT_MAX_GAP_S = 2 / NOMINAL_CAPTURE_HZ;

/** Tolerance on the unit norm of the (s, t, n) axes for a renderable frame. */
export const ISP_AXIS_UNIT_TOLERANCE = 1e-6;

export function isFiniteVec3(v: Vec3 | null | undefined): v is Vec3 {
  return Array.isArray(v) && v.length === 3 && v.every((n) => Number.isFinite(n));
}

/** Convert right-handed Z-up [x, y, z] into Three.js right-handed Y-up (x, z, -y). */
export function vec3ToThreeYUp(vec: Vec3): THREE.Vector3 {
  return new THREE.Vector3(vec[0], vec[2], -vec[1]);
}

/**
 * Geometric validity criterion for a frame (ribbon vertices and shaft):
 * the frame must be valid, finite, and carry unit-length s/t/n axes. A zero
 * axis is degenerate — the renderer never substitutes a stand-in axis.
 */
export function ispFrameUsable(frame: IspDynamicFrame | null | undefined): frame is IspDynamicFrame {
  if (!frame || !frame.valid || !Number.isFinite(frame.t_s)) return false;
  if (!isFiniteVec3(frame.hub_m) || !isFiniteVec3(frame.head_m)) return false;
  return (['shaft_s', 'tangent_t', 'normal_n'] as const).every((key) => {
    const v = frame[key];
    return isFiniteVec3(v) && Math.abs(Math.hypot(v[0], v[1], v[2]) - 1) <= ISP_AXIS_UNIT_TOLERANCE;
  });
}

/**
 * Shared time-gap predicate used by both the 3D force arrows and the HUD:
 * true when the frame carries an explicit `'time_gap'` flag or when `dt` from
 * `prevFrame` is non-positive or exceeds `maxGapS`.
 */
export function ispFrameHasTimeGap(
  frame: IspDynamicFrame | null | undefined,
  prevFrame?: IspDynamicFrame | null,
  maxGapS = DEFAULT_MAX_GAP_S,
): boolean {
  if (!frame) return false;
  if (frame.degeneracy_flags.includes('time_gap')) return true;
  if (!prevFrame || !Number.isFinite(frame.t_s) || !Number.isFinite(prevFrame.t_s)) return false;
  const dt = frame.t_s - prevFrame.t_s;
  return !(dt > 0) || dt > maxGapS;
}

/**
 * The single display-validity criterion shared by the 3D force arrows and the
 * HUD: geometrically usable (`ispFrameUsable`) and not sitting across a time
 * gap (`!ispFrameHasTimeGap`).
 */
export function ispFrameDisplayable(
  frame: IspDynamicFrame | null | undefined,
  prevFrame?: IspDynamicFrame | null,
  maxGapS = DEFAULT_MAX_GAP_S,
): frame is IspDynamicFrame {
  return ispFrameUsable(frame) && !ispFrameHasTimeGap(frame, prevFrame, maxGapS);
}

/**
 * Payload-level guard, mirroring the established posture of
 * segmentForceFrame.ts: refuse to render a scene that does not declare the
 * units, sign convention, and coordinate frame the Y-up mapping assumes, so a
 * mislabelled payload fails closed instead of silently mis-plotting.
 */
export function ispScenePayloadUsable(scene: IspDynamicSceneData | null | undefined): scene is IspDynamicSceneData {
  if (!scene || scene.schema_version !== 'isp_scene.v1') return false;
  if (scene.coordinate_frame !== 'world_z_up') return false;
  if (scene.sign_convention !== 'tension-positive') return false;
  const u = scene.units;
  return u?.force === 'N' && u?.length === 'm' && u?.time === 's';
}

function isUsableArrowGlyph(glyph: ArrowGlyph | null | undefined): glyph is ArrowGlyph {
  if (!glyph || typeof glyph.label !== 'string' || !glyph.label) return false;
  if (!isFiniteVec3(glyph.tail_m) || !isFiniteVec3(glyph.head_base_m) || !isFiniteVec3(glyph.tip_m)) return false;
  if (!(glyph.shaft_radius_m > 0) || !(glyph.head_radius_m > 0) || !Number.isFinite(glyph.magnitude)) return false;
  if (glyph.units !== 'N' || typeof glyph.clamped !== 'boolean') return false;
  return Array.isArray(glyph.rgba) && glyph.rgba.length === 4 && glyph.rgba.every((c) => Number.isFinite(c) && c >= 0 && c <= 1);
}

/**
 * The serialized arrows a frame may contribute to the scene: only displayable
 * frames render (usable geometry and no time gap), malformed glyphs drop, and
 * a zero or invalid force is simply an absent glyph (#16027). No scaling
 * happens here.
 */
export function ispRenderableArrows(
  frame: IspDynamicFrame | null | undefined,
  prevFrame?: IspDynamicFrame | null,
  maxGapS = DEFAULT_MAX_GAP_S,
): ArrowGlyph[] {
  if (!ispFrameDisplayable(frame, prevFrame, maxGapS)) return [];
  return (frame.arrows ?? []).filter(isUsableArrowGlyph);
}

/** Map one serialized glyph's coordinates Z-up to Three.js Y-up; geometry is untouched. */
export function glyphToThreeYUp(glyph: ArrowGlyph): ArrowGlyph {
  const map = (v: Vec3): [number, number, number] => {
    const y = vec3ToThreeYUp(v);
    return [y.x, y.y, y.z];
  };
  return { ...glyph, tail_m: map(glyph.tail_m), head_base_m: map(glyph.head_base_m), tip_m: map(glyph.tip_m) };
}

function buildRibbonBufferGeometry(frames: readonly IspDynamicFrame[], frameIndices: number[], halfWidthM: number): THREE.BufferGeometry {
  const rows: Array<{ left: THREE.Vector3; right: THREE.Vector3; u: number }> = [];
  if (frameIndices.length === 1) {
    const f = frames[frameIndices[0]];
    const c = vec3ToThreeYUp(f.head_m);
    const cross = vec3ToThreeYUp(f.normal_n).normalize().multiplyScalar(halfWidthM);
    const t = vec3ToThreeYUp(f.tangent_t).normalize().multiplyScalar(halfWidthM * 0.25);
    rows.push({ left: c.clone().sub(t).sub(cross), right: c.clone().sub(t).add(cross), u: 0 }, { left: c.clone().add(t).sub(cross), right: c.clone().add(t).add(cross), u: 1 });
  } else {
    const denom = frameIndices.length - 1;
    frameIndices.forEach((idx, stepIdx) => {
      const f = frames[idx];
      const c = vec3ToThreeYUp(f.head_m);
      const cross = vec3ToThreeYUp(f.normal_n).normalize().multiplyScalar(halfWidthM);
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

/** Build dynamic ISP ribbon segments split cleanly on unusable frames or dt > maxGapS. */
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
    if (!ispFrameUsable(f)) {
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

const fmt = (val: number | null | undefined, digits: number): string =>
  val !== null && val !== undefined && Number.isFinite(val) ? val.toFixed(digits) : '--';

/** Format synchronized ISP force, kinematics, arrow-clamp, and validity status for the HUD panel. */
export function formatIspReadout(
  frame: IspDynamicFrame | null | undefined,
  maxGapS = DEFAULT_MAX_GAP_S,
  prevFrame?: IspDynamicFrame | null,
): IspReadoutState {
  const timeGap = ispFrameHasTimeGap(frame, prevFrame, maxGapS);
  const isValid = ispFrameDisplayable(frame, prevFrame, maxGapS);
  const status: IspReadoutStatus = isValid ? 'valid' : !frame || timeGap ? 'invalid_gap' : 'degenerate';
  const mf = isValid ? frame?.mackenzie_force ?? null : null;
  const omega = isValid && isFiniteVec3(frame?.omega_plane_rad_s) ? frame.omega_plane_rad_s : null;
  const omegaNorm = omega ? Math.hypot(omega[0], omega[1], omega[2]) : null;
  const incRate = isValid && frame?.inclination_rate_deg_s !== undefined ? frame.inclination_rate_deg_s : null;
  const tVal = frame && Number.isFinite(frame.t_s) ? frame.t_s : null;
  const arrows = ispRenderableArrows(frame, prevFrame, maxGapS);
  const clampedCount = arrows.filter((g) => g.clamped).length;

  return {
    t_s: fmt(tVal, 3), f_s: fmt(mf?.f_shaft_n, 1), f_t: fmt(mf?.f_tangent_n, 1), f_n: fmt(mf?.f_normal_n, 1),
    elevation_deg: fmt(mf?.elevation_deg, 1), omega_norm: fmt(omegaNorm, 2), inclination_rate_deg_s: fmt(incRate, 1),
    status, degeneracyFlags: frame?.degeneracy_flags ?? [], arrowCount: arrows.length, clampedCount,
    values: {
      t_s: tVal, f_s: mf?.f_shaft_n ?? null, f_t: mf?.f_tangent_n ?? null, f_n: mf?.f_normal_n ?? null,
      elevation_deg: mf?.elevation_deg ?? null, omega_norm: omegaNorm, inclination_rate_deg_s: incRate,
    },
  };
}
