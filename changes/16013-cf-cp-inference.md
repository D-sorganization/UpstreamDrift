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

Left for the author and epic #16010 because they are study-design decisions rather than local defects: the absent preregistration record itself, multiplicity control across the four ~5 %-level screens run on the same residuals, and the `ci_low_95` / `ci_high_95` percentile naming. No threshold value was moved.
