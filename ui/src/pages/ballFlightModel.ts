import { getFieldMetadata } from "@/ux/fieldMetadata";
import { isInRange } from "@/ux/fieldHelpers";

/** Mirrors the desktop tracer's per-model color cycle. */
export const MODEL_COLORS = [
  "#ef4444", // red
  "#3b82f6", // blue
  "#22c55e", // green
  "#e879f9", // magenta
  "#eab308", // yellow
  "#06b6d4", // cyan
  "#f97316", // orange
] as const;

/** Launch-condition field ids (registry-backed; single source of units). */
export const LAUNCH_FIELD_IDS = [
  "ball_flight.ball_speed",
  "ball_flight.launch_angle",
  "ball_flight.azimuth_angle",
  "ball_flight.spin_rate",
  "ball_flight.spin_axis_tilt",
  "ball_flight.wind_speed",
  "ball_flight.wind_direction",
] as const;

export type LaunchFieldId = (typeof LAUNCH_FIELD_IDS)[number];

/**
 * Validate the form values against the metadata registry.
 *
 * Returns the field ids whose values are missing, non-numeric, or outside
 * the declared valid range.
 */
export function invalidLaunchFields(
  values: Record<LaunchFieldId, string>,
): LaunchFieldId[] {
  return LAUNCH_FIELD_IDS.filter((fieldId) => {
    const raw = values[fieldId];
    const parsed = Number(raw);
    if (raw.trim() === "" || Number.isNaN(parsed)) return true;
    return !isInRange(getFieldMetadata(fieldId), parsed);
  });
}

/** Color for the i-th selected model (cycles like the desktop palette). */
export function modelColor(index: number): string {
  return MODEL_COLORS[index % MODEL_COLORS.length];
}

/**
 * Label an imported trajectory with both its family and model (ADR-0047 H3,
 * issue #9352): never `model_name` alone, so an imported curve can never be
 * confused with one the UD registry itself computed.
 */
export function importedCurveLabel(result: {
  model_family: string;
  model_name: string;
}): string {
  return `${result.model_family} / ${result.model_name}`;
}

/** Immutable snapshot of launch conditions and selected models at execution time (R10, #11150). */
export interface BallFlightInputSnapshot {
  values: Record<LaunchFieldId, string>;
  models: string[];
}

/** Check if current launch input values differ from the committed snapshot. */
export function areInputsChanged(
  values: Record<LaunchFieldId, string>,
  snapshot: BallFlightInputSnapshot | null,
): boolean {
  if (!snapshot) return false;
  return LAUNCH_FIELD_IDS.some((id) => values[id] !== snapshot.values[id]);
}

/** Check if current model selection differs from the committed snapshot. */
export function areModelsChanged(
  models: string[],
  snapshot: BallFlightInputSnapshot | null,
): boolean {
  if (!snapshot) return false;
  if (models.length !== snapshot.models.length) return true;
  const set = new Set(snapshot.models);
  return models.some((m) => !set.has(m));
}

/** Format a human-readable summary of the committed input snapshot. */
export function snapshotSummary(snapshot: BallFlightInputSnapshot): string {
  const v = snapshot.values;
  const speed = v["ball_flight.ball_speed"] ?? "";
  const angle = v["ball_flight.launch_angle"] ?? "";
  const spin = v["ball_flight.spin_rate"] ?? "";
  const tilt = v["ball_flight.spin_axis_tilt"] ?? "";
  const windSpd = v["ball_flight.wind_speed"] ?? "";
  const windDir = v["ball_flight.wind_direction"] ?? "";
  return `${speed} m/s · ${angle}° · ${spin} RPM · tilt ${tilt}° · wind ${windSpd} m/s @ ${windDir}°`;
}

// Spin-axis view and illustrative impact — issue #18320
//
// Domain logic (curve direction, slowdown factor, spin-axis unit vector and
// the illustrative compression contract) lives in the shared headless core
// `src/shared/python/physics/ball_flight_spin_view.py` and reaches this
// client through `POST /api/tools/ball-flight/simulate` (#18328). This module
// keeps only the types of that API payload and the SVG render math.

export type CurveDirection = "left" | "right" | "straight";

/** Spin readout returned by the REST API (headless core schema v1.0.0). */
export interface SpinReadout {
  schema_version: string;
  spin_rate_rpm: number;
  axis_tilt_deg: number;
  spin_axis_unit: [number, number, number];
  display_rev_per_sec: number;
  display_period_s: number | null;
  slowdown_factor: number;
  curve_direction: CurveDirection;
  curve_label: string;
}

export type ImpactPhase = "approach" | "contact" | "launch" | "settle";

/** Illustrative impact-cycle contract returned by the REST API. */
export interface ImpactContract {
  illustrative: boolean;
  cycle_s: number;
  static_pos: number;
  approach_end: number;
  contact_end: number;
  launch_end: number;
  compression_fraction: number;
  phase_labels: Record<ImpactPhase, string>;
}

export function formatSpinRate(rpm: number): string {
  return `${rpm.toLocaleString("en-US", { maximumFractionDigits: 0 })} RPM`;
}

export function formatAxisTilt(axisTiltDeg: number): string {
  return `${axisTiltDeg > 0 ? "+" : ""}${axisTiltDeg.toFixed(1)}°`;
}

// Render geometry for the spin-axis SVG and the illustrative impact canvas.

export type Vec3 = readonly [number, number, number];
const DEG = Math.PI / 180;

export const IMPACT_BALL_R = 20, GROUND_Y = 122, CONTACT_X = 135, CLUB_REST_X = 250;

/** Rodrigues rotation of `p` about unit `axis` by `angle` (right-hand rule). */
export function rotateAboutAxis(p: Vec3, axis: Vec3, angle: number): Vec3 {
  const cos = Math.cos(angle), sin = Math.sin(angle), k = 1 - cos;
  const [ax, ay, az] = axis;
  const dot = ax * p[0] + ay * p[1] + az * p[2];
  const cx = ay * p[2] - az * p[1], cy = az * p[0] - ax * p[2], cz = ax * p[1] - ay * p[0];
  return [p[0] * cos + cx * sin + ax * dot * k, p[1] * cos + cy * sin + ay * dot * k, p[2] * cos + cz * sin + az * dot * k];
}

/** Deterministic synthetic dimple seeds plus one marker that makes spin legible. */
export const DIMPLES: Vec3[] = Array.from({ length: 46 }, (_, i) => {
  const z = 1 - (2 * i + 1) / 46;
  const ring = Math.sqrt(Math.max(0, 1 - z * z));
  const theta = Math.PI * (3 - Math.sqrt(5)) * i;
  return [ring * Math.cos(theta), ring * Math.sin(theta), z];
});
export const LOGO: Vec3 = [0, 0, 1];

/** Orthographic projection of the near hemisphere, viewer behind the ball. */
export function projectBallPoints(points: readonly Vec3[], axis: Vec3, angle: number): Array<{ x: number; y: number; depth: number; scale: number; opacity: number }> {
  return points
    .map((p) => rotateAboutAxis(p, axis, angle))
    .filter((q) => q[0] <= 0.05)
    .map(([qx, qy, qz]) => ({ x: -qy, y: qz, depth: -qx, scale: 0.55 + 0.45 * ((1 - qx) / 2), opacity: 0.25 + 0.65 * ((1 - qx) / 2) }))
    .sort((a, b) => a.depth - b.depth);
}

/** One schematic frame of the illustrative impact cycle (SVG units). */
export interface ImpactFrame {
  phase: ImpactPhase; progress: number; compression: number; faceX: number;
  ballCx: number; ballCy: number; ballRx: number; ballRy: number; ballOpacity: number;
}

/** Evaluate the schematic impact cycle at `cyclePos` using the API contract. */
export function impactFrameAt(cyclePos: number, contract: ImpactContract): ImpactFrame {
  if (!Number.isFinite(cyclePos)) throw new Error(`cyclePos must be finite; got ${cyclePos}`);
  const pos = ((cyclePos % 1) + 1) % 1;
  const REST_CX = CONTACT_X - IMPACT_BALL_R, REST_CY = GROUND_Y - IMPACT_BALL_R;
  const rest = { compression: 0, faceX: CONTACT_X, ballCx: REST_CX, ballCy: REST_CY, ballRx: IMPACT_BALL_R, ballRy: IMPACT_BALL_R, ballOpacity: 1 };
  if (pos < contract.approach_end) {
    const u = pos / contract.approach_end;
    return { ...rest, phase: "approach", progress: u, faceX: CLUB_REST_X - (CLUB_REST_X - CONTACT_X) * (1 - (1 - u) ** 2) };
  }
  if (pos < contract.contact_end) {
    const u = (pos - contract.approach_end) / (contract.contact_end - contract.approach_end);
    const compression = Math.sin(Math.PI * u);
    const shrink = 1 - contract.compression_fraction * compression;
    const ballRx = IMPACT_BALL_R * shrink, ballRy = IMPACT_BALL_R / shrink;
    return { phase: "contact", progress: u, compression, faceX: CONTACT_X, ballCx: CONTACT_X - ballRx, ballCy: GROUND_Y - ballRy, ballRx, ballRy, ballOpacity: 1 };
  }
  if (pos < contract.launch_end) {
    const u = (pos - contract.contact_end) / (contract.launch_end - contract.contact_end);
    const d = 170 * u;
    return { ...rest, phase: "launch", progress: u, ballCx: REST_CX - Math.cos(22 * DEG) * d, ballCy: REST_CY - Math.sin(22 * DEG) * d, ballOpacity: u > 0.7 ? Math.max(0, 1 - (u - 0.7) / 0.3) : 1 };
  }
  return { ...rest, phase: "settle", progress: (pos - contract.launch_end) / (1 - contract.launch_end), faceX: CLUB_REST_X, ballOpacity: 0 };
}
