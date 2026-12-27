import type { MatchedSwingRun } from "@/api/matchedSwings";

/** Some ledger keys are commit or model IDs. Do not infer input identity. */
export function relation(a: string | null, b: string | null) {
  const complete = /^[a-f0-9]{64}$/i;
  if (!a || !b || !complete.test(a) || !complete.test(b)) return "Unverified";
  return a.toLowerCase() === b.toLowerCase() ? "Same reported key" : "Different keys";
}

const fields = [
  ["Whole", "whole_marker_rmse_m", "mm"],
  ["Early", "early_marker_rmse_m", "mm"],
  ["Terminal", "terminal_marker_rmse_m", "mm"],
  ["Club", "club_marker_rmse_m", "mm"],
  ["Pelvis yaw", "pelvis_yaw_rmse_rad", "deg"],
] as const;

function measured(value: number | null | undefined) {
  return value != null && value >= 0 && Number.isFinite(value * 1000) ? value : null;
}

function horizon(run: MatchedSwingRun) {
  const seconds = run.horizon_s;
  const reported = run.capabilities.horizon_s;
  return seconds !== null && Number.isFinite(seconds) && seconds > 0 &&
    (reported === null || reported === seconds) ? seconds : null;
}

function same(a: string | null, b: string | null) {
  return !!a?.trim() && a === b;
}

export function compareEvidence(a: MatchedSwingRun, b: MatchedSwingRun, verified: boolean) {
  const blocks: string[] = [];
  if (!same(a.capture, b.capture)) blocks.push("Capture labels differ or are missing");
  if (!same(a.lane, b.lane)) blocks.push("Lanes differ or are missing");
  if (!same(a.capabilities.candidate_profile, b.capabilities.candidate_profile))
    blocks.push("Profiles differ or are missing");
  if (horizon(a) === null || horizon(a) !== horizon(b))
    blocks.push("Horizons differ, conflict or are missing");

  const values = fields.map(([label, key, unit]) => {
    const left = measured(a.metrics[key]);
    const right = measured(b.metrics[key]);
    const delta = verified && !blocks.length && left !== null && right !== null ? right - left : null;
    return { label, unit, left, right, delta };
  });
  const scales = { mm: 0, deg: 0 };
  for (const { unit, left, right } of values)
    scales[unit] = Math.max(scales[unit], left ?? 0, right ?? 0);
  return { blocks, rows: values.map((row) => ({ ...row, scale: scales[row.unit] })) };
}
