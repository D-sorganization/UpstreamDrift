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
  ["Pelvis Yaw", "pelvis_yaw_rmse_rad", "deg"],
] as const;

function measured(value: number | null | undefined) {
  return value != null && value >= 0 && Number.isFinite(value * 1000) ? value : null;
}

/** The ledger rounds some horizons to four places and passes others through. */
export function fourPlaces(seconds: number | null) {
  return seconds === null ? null : Number(seconds.toFixed(4));
}

function horizon(run: MatchedSwingRun) {
  const seconds = fourPlaces(run.horizon_s);
  const reported = fourPlaces(run.capabilities.horizon_s);
  return seconds !== null && Number.isFinite(seconds) && seconds > 0 &&
    (reported === null || reported === seconds) ? seconds : null;
}

function same(a: string | null, b: string | null) {
  return !!a?.trim() && a === b;
}

/**
 * `blocks` lists what the ledger itself shows to be unlike or cannot show at
 * all. Rows then carry no scale, so nothing can be read as a ranking.
 * A manual confirmation cannot supply an absent model profile.
 */
export function compareEvidence(a: MatchedSwingRun, b: MatchedSwingRun, verified: boolean) {
  const blocks: string[] = [];
  if (!same(a.capture, b.capture)) blocks.push("Capture labels differ or are missing");
  if (!same(a.lane, b.lane)) blocks.push("Lanes differ or are missing");
  const profiles = [a, b].map((run) => run.capabilities.candidate_profile);
  const missingProfile = profiles.some((profile) => !profile?.trim());
  if (missingProfile) blocks.push("Both receipts must name a model profile");
  else if (profiles[0] !== profiles[1]) blocks.push("Model profiles differ");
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
  const rows = values.map((row) => ({ ...row, scale: blocks.length ? null : scales[row.unit] }));
  return { blocks, missingProfile, rows };
}
