import { expect, it } from "vitest";
import { selected, other } from "./fixtures";
import { compareEvidence, relation } from "./comparison";

it("requires a complete reported key and distinguishes a prefix collision", () => {
  const a = "a".repeat(64);
  expect(relation(a, a.toUpperCase())).toBe("Same reported key");
  expect(relation(a, a.slice(0, 63) + "b")).toBe("Different keys");
  for (const value of [null, "", "model", "z".repeat(64), a.slice(0, 40)])
    expect(relation(value, value)).toBe("Unverified");
});

it("uses one metre scale and a separate angle scale, with signed B minus A", () => {
  const result = compareEvidence(other, selected, true);
  expect(result.blocks).toEqual([]);
  expect(result.rows[0]).toMatchObject({ left: 0.01, right: 0.007, scale: 0.04 });
  expect(result.rows[0].delta).toBeCloseTo(-0.003);
  expect(result.rows[3].delta).toBeNull();
  expect(result.rows[4]).toMatchObject({ unit: "deg", scale: Math.PI / 2, delta: Math.PI / 2 });
  expect(compareEvidence(other, selected, false).rows.every((r) => r.delta === null)).toBe(true);
});

it("withholds differences for conflicting or unknown evaluation contexts", () => {
  for (const change of [
    { lane: "other" }, { horizon_s: 0.5 }, { horizon_s: null },
    { capture: null }, { capture: "iron" },
    { capabilities: { ...other.capabilities, candidate_profile: null } },
    { capabilities: { ...other.capabilities, horizon_s: 0.9 } },
  ]) {
    const report = compareEvidence({ ...other, ...change }, selected, true);
    expect(report.blocks.length).toBeGreaterThan(0);
    expect(report.rows.every((row) => row.delta === null)).toBe(true);
    // Bars on one scale would still read as a ranking. The values stay listed.
    expect(report.rows.every((row) => row.scale === null)).toBe(true);
    expect(report.rows[0]).toMatchObject({ left: 0.01, right: 0.007 });
  }
});

it("treats a horizon the ledger rounded to four places as the same horizon", () => {
  const at = (run: typeof selected, horizon_s: number) =>
    ({ ...run, horizon_s, capabilities: { ...run.capabilities, horizon_s } });
  const pair = (a: number, b: number) =>
    compareEvidence(at(other as typeof selected, a), at(selected, b), true).blocks;
  expect(pair(1.8138888888888889, 1.8139)).toEqual([]);
  expect(pair(1.8138888888888889, 1.8167)).toHaveLength(1); // One frame at 360 Hz.
});

it("leaves an unnamed profile to the coach only when neither receipt has one", () => {
  const strip = (run: typeof selected) =>
    ({ ...run, capabilities: { ...run.capabilities, candidate_profile: null } });
  const pair = compareEvidence(strip(other as typeof selected), strip(selected), true);
  expect(pair).toMatchObject({ blocks: [], unnamed: true });
  expect(pair.rows[0].delta).toBeCloseTo(-0.003);
  expect(compareEvidence(strip(other as typeof selected), strip(selected), false).rows[0].delta).toBeNull();
  expect(compareEvidence(strip(other as typeof selected), selected, true).blocks).toHaveLength(1);
  expect(compareEvidence(other, selected, true).unnamed).toBe(false);
});

it("distinguishes true zero from negative, missing or non-finite errors", () => {
  const r = compareEvidence(other, { ...selected, metrics: {
    whole_marker_rmse_m: 0, early_marker_rmse_m: -1, terminal_marker_rmse_m: Infinity,
    pelvis_yaw_rmse_rad: NaN,
  } }, true);
  expect(r.rows.map((row) => row.right)).toEqual([0, null, null, null, null]);
  expect(r.rows[0].delta).toBe(-0.01);
});
