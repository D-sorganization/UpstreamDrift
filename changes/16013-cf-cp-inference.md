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

## The Recorded Budget, the Reference Family, and an Actual Lock (#16013)

Three items from the review's minimum were still open at head `3b6cf12e31`. Two lanes recorded the first as blocked on #16049 ("not on this branch yet, so nothing here imports it"); #16049 merged at 14:04Z on 2026-11-29, so the seam exists and the deferral no longer holds.

- `parity_tolerances.yaml` gained a `cf_cp_inference` regime with `issues: [16013]`, and `PREREGISTERED_WP3_DECISIONS` now reads `alpha` 0.05, `n_boot` 200 and `power_target` 0.80 through `registered_maximum` instead of mirroring them. The frozen record and the sha256 digest over it stay, but there is now one home for the numbers and it is the versioned contract the repo already drift-checks — which is what "against `admission.py:96-103` and versioned `parity_tolerances.yaml`, the honest name for this module is post-hoc screen" was pointing at. Values are unchanged; the schema carries maxima only, so the regime description states that these are pinned levels and the module requires exact equality.
- `HartiganDipResult` carries `reference_family` and `reference_note`. The dip is only affine-invariant, so the reference family materially changes the null — measured at null p95 0.0219 (normal) against 0.0278 (uniform), ~35 % apart from Hartigan's standard uniform calibration — and a bare `dip_statistic` invited comparison against published critical values it was not produced under. The result now says which family it came from.
- `estimate_screen_cluster_power` composes the screen with its own power estimate. `effect_size_d` was emitted and the parameter renamed, but the review's point was that _no call site connected them_, which is why the PR never stated its own sensitivity; the non-centrality is now `n_eff * effect_size_d**2` by construction rather than a caller's hand conversion from nats.
- `compute_post_lock_concordance` takes a `Wp3AnalysisLock` instead of `analysis_locked: bool`. The review called the bool "a self-asserted flag with no lock record behind it — the same hole as WP-1 #16028 `unblind(lock_verified=...)`, and it is what the 'post-lock' wording is supposed to mean". The lock must name a `lock_ref` and a `locked_at`, and its `plan_digest` is checked against the live plan on construction, so a lock taken against a superseded plan cannot authorize the metric; the ref is carried out on the result. This is provenance the caller must supply, not a keystore this WP has a serializer for — the lock is still attested rather than verified, which a re-reviewer should read as the honest remaining limit.

No threshold value was moved. Left as study-design for epic #16010: the pre-registration prose and hypothesis naming.
