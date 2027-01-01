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

/** On-screen spin runs at 1/SPIN_SLOWDOWN_FACTOR of the real rate so it reads. */
export const SPIN_SLOWDOWN_FACTOR = 60;
/** |tilt| (deg) at or below this reads as pure backspin; |lateral| (m) as straight. */
export const STRAIGHT_TILT_EPSILON_DEG = 0.05;
export const STRAIGHT_LATERAL_EPSILON_M = 0.05;

export type CurveDirection = "left" | "right" | "straight";

/** Spin state shown beside the drawn flight, from the committed launch values. */
export interface SpinReadout {
  spinRateRpm: number;
  axisTiltDeg: number;
  /** Slowed angular rate on screen, revolutions per second. */
  displayRevPerSec: number;
  /** Seconds per on-screen revolution; null for a non-spinning ball. */
  displayPeriodS: number | null;
  slowdownFactor: number;
  curveDirection: CurveDirection;
  curveLabel: string;
}

/**
 * Flight-model convention (`UnifiedLaunchConditions.get_spin_vector`, UD-07):
 * x downrange, y left, z up. Positive tilt adds sidespin about +Z, so the
 * Magnus force curves the ball toward +Y (left, draw/hook); negative -> right.
 */
export function curveDirectionFromTilt(axisTiltDeg: number): CurveDirection {
  if (!Number.isFinite(axisTiltDeg) || Math.abs(axisTiltDeg) > 90) {
    throw new Error(`axisTiltDeg must be finite and within [-90, 90]; got ${axisTiltDeg}`);
  }
  if (Math.abs(axisTiltDeg) <= STRAIGHT_TILT_EPSILON_DEG) return "straight";
  return axisTiltDeg > 0 ? "left" : "right";
}

/** Curve direction of the drawn flight (+Y is left); falls back to the tilt sign. */
export function curveDirectionForFlight(axisTiltDeg: number, drawnLateralM?: number | null): CurveDirection {
  const tiltDirection = curveDirectionFromTilt(axisTiltDeg);
  if (drawnLateralM === null || drawnLateralM === undefined || !Number.isFinite(drawnLateralM)) {
    return tiltDirection;
  }
  if (Math.abs(drawnLateralM) <= STRAIGHT_LATERAL_EPSILON_M) return "straight";
  return drawnLateralM > 0 ? "left" : "right";
}

export function curveDirectionLabel(direction: CurveDirection): string {
  if (direction === "left") return "Draw / hook — curves left";
  if (direction === "right") return "Fade / slice — curves right";
  return "Straight — pure backspin";
}

export function formatSpinRate(rpm: number): string {
  return `${rpm.toLocaleString("en-US", { maximumFractionDigits: 0 })} RPM`;
}

export function formatAxisTilt(axisTiltDeg: number): string {
  return `${axisTiltDeg > 0 ? "+" : ""}${axisTiltDeg.toFixed(1)}°`;
}

/** Build the spin readout from the committed launch values behind the drawn flight. */
export function buildSpinReadout(values: Record<LaunchFieldId, string>, drawnLateralM?: number | null): SpinReadout {
  const spinRateRpm = Number(values["ball_flight.spin_rate"]);
  const axisTiltDeg = Number(values["ball_flight.spin_axis_tilt"]);
  if (!Number.isFinite(spinRateRpm) || spinRateRpm < 0) {
    throw new Error(`spin rate must be a finite RPM >= 0; got ${values["ball_flight.spin_rate"]}`);
  }
  if (!Number.isFinite(axisTiltDeg) || Math.abs(axisTiltDeg) > 90) {
    throw new Error(`spin-axis tilt must be finite and within [-90, 90] deg; got ${values["ball_flight.spin_axis_tilt"]}`);
  }
  const displayRevPerSec = spinRateRpm / 60 / SPIN_SLOWDOWN_FACTOR;
  const curveDirection = curveDirectionForFlight(axisTiltDeg, drawnLateralM);
  return {
    spinRateRpm, axisTiltDeg, displayRevPerSec,
    displayPeriodS: displayRevPerSec > 0 ? 1 / displayRevPerSec : null,
    slowdownFactor: SPIN_SLOWDOWN_FACTOR, curveDirection, curveLabel: curveDirectionLabel(curveDirection),
  };
}

// Spin-axis view geometry and illustrative impact frames — issue #18320

export type Vec3 = readonly [number, number, number];
const DEG = Math.PI / 180;

/** Peak radial compression fraction of the ball (schematic, illustrative). */
export const ILLUSTRATIVE_COMPRESSION_FRACTION = 0.28;
/** Duration of one schematic impact cycle on screen, seconds. */
export const IMPACT_CYCLE_S = 2.6;

const IMPACT_BALL_R = 20, GROUND_Y = 122, CONTACT_X = 135, CLUB_REST_X = 250;
const REST_CX = CONTACT_X - IMPACT_BALL_R, REST_CY = GROUND_Y - IMPACT_BALL_R;
const APPROACH_END = 0.32, CONTACT_END = 0.5, LAUNCH_END = 0.92;
/** Contact-cycle position of the static frame shown under reduced motion. */
export const STATIC_IMPACT_POS = (APPROACH_END + CONTACT_END) / 2;

/** Unit angular-velocity axis of the ball in the flight frame (azimuth 0). */
export function spinAxisUnit(axisTiltDeg: number): Vec3 {
  const t = axisTiltDeg * DEG;
  return [0, -Math.cos(t), Math.sin(t)];
}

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

export type ImpactPhase = "approach" | "contact" | "launch" | "settle";

/** One schematic frame of the illustrative impact cycle (SVG units). */
export interface ImpactFrame {
  phase: ImpactPhase; progress: number; compression: number; faceX: number;
  ballCx: number; ballCy: number; ballRx: number; ballRy: number; ballOpacity: number;
}

/** Evaluate the schematic impact cycle at `cyclePos` (wraps to [0, 1)). */
export function impactFrameAt(cyclePos: number): ImpactFrame {
  if (!Number.isFinite(cyclePos)) throw new Error(`cyclePos must be finite; got ${cyclePos}`);
  const pos = ((cyclePos % 1) + 1) % 1;
  const rest = { compression: 0, faceX: CONTACT_X, ballCx: REST_CX, ballCy: REST_CY, ballRx: IMPACT_BALL_R, ballRy: IMPACT_BALL_R, ballOpacity: 1 };
  if (pos < APPROACH_END) {
    const u = pos / APPROACH_END;
    return { ...rest, phase: "approach", progress: u, faceX: CLUB_REST_X - (CLUB_REST_X - CONTACT_X) * (1 - (1 - u) ** 2) };
  }
  if (pos < CONTACT_END) {
    const u = (pos - APPROACH_END) / (CONTACT_END - APPROACH_END);
    const compression = Math.sin(Math.PI * u);
    const shrink = 1 - ILLUSTRATIVE_COMPRESSION_FRACTION * compression;
    const ballRx = IMPACT_BALL_R * shrink, ballRy = IMPACT_BALL_R / shrink;
    return { phase: "contact", progress: u, compression, faceX: CONTACT_X, ballCx: CONTACT_X - ballRx, ballCy: GROUND_Y - ballRy, ballRx, ballRy, ballOpacity: 1 };
  }
  if (pos < LAUNCH_END) {
    const u = (pos - CONTACT_END) / (LAUNCH_END - CONTACT_END);
    const d = 170 * u;
    return { ...rest, phase: "launch", progress: u, ballCx: REST_CX - Math.cos(22 * DEG) * d, ballCy: REST_CY - Math.sin(22 * DEG) * d, ballOpacity: u > 0.7 ? Math.max(0, 1 - (u - 0.7) / 0.3) : 1 };
  }
  return { ...rest, phase: "settle", progress: (pos - LAUNCH_END) / (1 - LAUNCH_END), faceX: CLUB_REST_X, ballOpacity: 0 };
}

export const IMPACT_PHASE_LABELS: Record<ImpactPhase, string> = { approach: "Approach", contact: "Contact — ball compressed", launch: "Launch", settle: "Reset" };
