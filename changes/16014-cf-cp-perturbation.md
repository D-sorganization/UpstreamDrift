---
issue: 16014
summary: "Add gated H2 radius-lock matched-phase perturbation sweep with WP-2 qualification gate and model_scenario provenance."
dl_state: "in_review"
next_step: "Merge PR after CI."
branch: "ag/16014-cf-cp-perturbation"
---

## Review-Driven Contract Repairs (#16014)

Repairs taken from the exact-head review at `c6f63b051090`, which verified this module's ordering, provenance and serialisation and objected that the gate accepts telemetry it never evaluated:

- `QualificationInput` gained the `__post_init__` it never had. Its four numeric fields are refused unless they are actual numbers, so `"4.5"` can no longer be coerced into a passing comparison. Finiteness and range deliberately stay the gate's decision, so every threshold still surfaces as a named violation instead of an exception.
- `work_ledger_status` lost its `"resolved"` default and must now be reported. An omitted WP-2 verdict can no longer be counted as an earned qualification — the same unevaluated-pass shape as `below_resolution_floor` in #16029 — and the gate already blocks any status that is not `"resolved"`.
- `QualificationGateResult` carries `applied_bounds` and `evaluated_inputs`, and `to_dict()` emits both, so `export_model_scenario_dict` shows which thresholds judged the verdict. Qualifying under `QualificationBounds(1e18, 1.0, 1e18, 1e-9)` was previously indistinguishable from rigorous qualification; it is not any more. Non-finite telemetry is recorded in its readable form so the payload stays valid under `allow_nan=False`.
- `H2PhaseSweepSample.to_dict()` tags its payload `provenance_tag="model_scenario"` with `observational_claim=False`, matching the module docstring's claim that every exported payload carries them.
- Phase and lock-strength validation moved ahead of the gate into `_validated_axes`. A blocked sweep previously returned quietly on axes that a qualified sweep would reject, reporting a caller error as a clean refusal.

Left alone by this section, because they need WP-1/WP-2 geometry and an empirical anchor rather than a local edit: the `speed_delta_mps` identity in `H2PhaseSweepSample.__post_init__`, the single-`eff_r` derivation of the nine samples, and the provenance of `contraction_ratio` and `release_lag_gain_deg`. No bound value was changed.
