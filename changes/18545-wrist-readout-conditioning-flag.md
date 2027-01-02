---
issue: 18545
summary: "Flag ill-conditioned wrist read-out frames at or above 60 deg ulnar deviation without clamping or smoothing, shade them in the wrist plots, and record non-neutral joint-order cross-talk."
dl_state: "in_review"
next_step: "Independent exact-head review of the PR; only an independent reviewer may arm after acceptance and green checks."
branch: "feat/18545-wrist-conditioning-flag"
paths: "src/shared/python/anatomical_angles/wrist.py,src/shared/python/anatomical_angles/swing_wrist_readout.py,scripts/plot_swing_wrist_readout.py"
---

Synthetic data only (#18545). Adds a per-frame conditioning flag on WristAngles, SideWristReadout and SwingWristReadout (True where abs(ulnar) >= 60 deg, about 2x ZXY amplification), never clamps or smooths angles, preserves the flag through convention and zero-reference conversion, and shades flagged spans in build_readout_figure and build_comparison_figure. Records non-neutral single-axis 30 deg cross-talk (3.69 deg and 4.34 deg, above the 0.5 deg #18396 target; joint-order change deferred to #18392).
