---
issue: 13044
summary: "OSL-7 Stage-1 to Stage-2 continuation contract: coarse-to-fine mesh schedule, fail-closed run budget and Stage-1 convergence gate, proper SO(3) y-up to z-up conversion, deterministic torque-to-muscle seed transfer, and an exploratory-locked RFC-8259 handoff seal"
dl_state: "shipped"
next_step: "OSL-7 continuation-contract slice shipped via this PR; the Stage-2 solve remains separate work."
branch: "gemini/predictive-continuation-contract-13044"
---

Lane note: the fragment keeps the SPEC.md change log out of the merge path
(RM-5 / Repository_Management#1894) while the PR adds the pure-Python,
OpenSim-free handoff contract under `src/shared/python/lifting/`. The Stage-2
continuation solve and any manuscript-tracked comparison stay out of scope and
are sealed as `exploratory` with `stage2_objective` / `tracked_comparison_rmse_rad`
left undefined.
