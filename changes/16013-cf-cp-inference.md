---
issue: 16013
summary: "CF/CP WP-3 preregistered H0 vs. H1 inference, Hartigan Dip, cluster power, held-out ELPD, and post-lock concordance."
---

## Review-Driven Repairs to the Recorded Thresholds (#16013)

Taken from the exact-head review at `e3bcb7c22946`, which found the statistics competent and objected that the decision constants were invisible or unreachable. Every value stays at the number the module already used; these changes make each one explicit, reported, or no longer self-confirming:

- `evaluate_heldout_elpd` now requires `discovery_golfer_ids` and refuses any id shared with the held-out cohort. Previously the same array could be passed as both sides and return `delta_elpd=255.3, z=30.7, replicates_h1=True`, because discovery membership was not even an input, so leakage was undetectable by construction.
- `HeldOutElpdResult` carries `n_boot`, `seed` and `alpha`. The replication verdict is obtainable by lowering the bootstrap count alone (measured in the review: n_boot 2/3/5 gave `True`, 10/200/2000 gave `False`), so the verdict now names the budget that produced it instead of leaving it to be reconstructed. The inline `1.96` became `norm.ppf(1 - alpha / 2)` under that recorded `alpha`.
- `hartigan_dip_screen` takes `alpha` (default 0.05, validated as `(0, 1)` exactly as `estimate_golfer_cluster_power` already validates its own) and reports it, replacing `pval < 0.05` at a site where the threshold was not a parameter and so could neither be recorded nor reported.
- `compute_post_lock_concordance` returns `cohens_kappa = None` when `1 - pe` is degenerate. The old branch answered agreement 1.00 **and** kappa 1.00 for a constant predictor on a constant label set, which is where kappa is undefined; the contingency counts and agreement rate are still reported so the vacuity stays visible.
- `GmmBicScreenResult` now emits `effect_size_d`, the fitted modes' standardized separation, and `estimate_golfer_cluster_power`'s fourth parameter is named `effect_size` to match it. The screen's `delta_bic` is in nats and was being consumed as a standardized mean difference, so feeding `delta_bic=531.5` into `ncp = n_eff * delta ** 2` saturated power at 1.00000000, and no call site connected the two.

Left for the author and epic #16010 as study-design decisions: the absent preregistration record itself, multiplicity control across the four ~5 %-level screens run on the same residuals, and the `ci_low_95` / `ci_high_95` percentile naming. No threshold value was moved.

## The Preregistration Record Now Exists (#16013)

The two deferred findings that are implementable against the repo's own contracts, not only against the unwritten epic, are closed here. Every threshold keeps its value; what changed is that they can no longer be shopped, and the family of screens they govern is finally recorded:

- `PREREGISTERED_WP3_DECISIONS` is the single frozen home of `alpha = 0.05`, `n_boot = 200` and `power_target = 0.80` (the last was an inline literal inside `delta_min`), and `WP3_PLAN_DIGEST` is the sha256 of its canonical JSON. `hartigan_dip_screen`, `estimate_golfer_cluster_power` and `evaluate_heldout_elpd` now refuse a deviating caller override the way `optimization/admission.py::_validate_tolerances` and the WP-2 ledger's `PREREGISTERED_CF_CP_TOLERANCES` already do, and every result carries the digest — so the review's "nothing here is preregistered: no hashlib, sha256, PREREGISTERED, digest or sealed plan" no longer holds, and a verdict provably came from the recorded plan.
- `WP3_SCREEN_FAMILY` records the four ~5 %-level screens the wave runs on the same residuals, and `holm_reject_family` is the Holm step-down over them: adjusted p-values, the rejected prefix, and a `HolmFamilyVerdict` whose `rejected` set is recomputed in `__post_init__` from its own adjusted p-values, so a combined replication claim cannot be manufactured by asserting a rejection the adjustment does not support. Multiplicity is now a named step instead of nothing controlling it across four screens.
- The `ci_low_95` / `ci_high_95` naming was fixed on the WP-2 side (`draw_low_quantile` / `draw_high_quantile` in #16029); this module emits no such field. The remaining study-design gap is epic #16010's to write down, not code's to invent.
