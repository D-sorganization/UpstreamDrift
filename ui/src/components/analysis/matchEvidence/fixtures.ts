import type { MatchedSwingRun } from "@/api/matchedSwings";

export const selected: MatchedSwingRun = {
  id: "two", engine: "engine B", lane: "matched", capture: "driver",
  horizon_s: 0.8, receipt_sha256: "a".repeat(64), candidate_sha256: "b".repeat(64),
  verdict: "REJECTED", reason: "Check the grip",
  capabilities: {
    has_candidate_npz: true, has_animation_gif: false, has_video_export: false,
    has_parity_report: false, candidate_profile: "dynamic", horizon_s: 0.8,
  },
  metrics: { whole_marker_rmse_m: 0.007, pelvis_yaw_rmse_rad: Math.PI / 2 },
};
export const other = { ...selected, id: "one", engine: "engine A",
  receipt_sha256: "c".repeat(64), verdict: "PASSED", reason: undefined,
  metrics: { whole_marker_rmse_m: 0.010, club_marker_rmse_m: 0.04, pelvis_yaw_rmse_rad: 0 },
};
