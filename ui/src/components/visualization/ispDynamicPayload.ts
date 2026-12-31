/** Wire types and admission rules shared by the importer and the lazy renderer. */
import type { ArrowGlyph } from '@/types/glyphs';

export type { ArrowGlyph };
export type Vec3 = readonly [number, number, number];
export type MacKenzieComponent = 'F_s' | 'F_t' | 'F_n';
export type IspReadoutStatus = 'valid' | 'degenerate' | 'invalid_gap';

export interface MacKenzieForceData {
  f_shaft_n: number;
  f_tangent_n: number;
  f_normal_n: number;
  elevation_deg: number;
}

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
  fsp?: {
    origin_m: Vec3;
    normal_n: Vec3;
    in_plane_x: Vec3;
    in_plane_y: Vec3;
    rmse_m: number;
  } | null;
  frames: IspDynamicFrame[];
  metadata?: Record<string, unknown>;
}

/**
 * Payload-level guard, mirroring the established posture of
 * segmentForceFrame.ts: refuse to render a scene that does not declare the
 * units, sign convention, and coordinate frame the Y-up mapping assumes, so a
 * mislabelled payload fails closed instead of silently mis-plotting.
 */
export function ispScenePayloadUsable(
  scene: IspDynamicSceneData | null | undefined,
): scene is IspDynamicSceneData {
  if (!scene || scene.schema_version !== 'isp_scene.v1') return false;
  if (scene.coordinate_frame !== 'world_z_up') return false;
  if (scene.sign_convention !== 'tension-positive') return false;
  const u = scene.units;
  return u?.force === 'N' && u?.length === 'm' && u?.time === 's';
}
