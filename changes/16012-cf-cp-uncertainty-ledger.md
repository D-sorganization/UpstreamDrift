---
issue: 16012
summary: "CF/CP WP-2: preregister the work-ledger closure budget, gate the audit on the residual it computes, and give the attrition audit a verdict."
---

## Swing Geometry No Longer Forks WP-1 (#16012)

The exact-head review at `8b78fa88b7` finding 4 measured `_compute_swing_observables` disagreeing with WP-1's `compute_release_observables` on the same fixture (kappa rel 9.9e-3, hub rate 9.7e-3): WP-2 used `_EPS = 1e-9`, default `edge_order=1` gradients and an interior-sample mask where WP-1 uses `HUB_SPEED_FLOOR_MPS = 1e-8`, `edge_order=2` and a full-array mean with stationary samples zero-filled, so "the" kappa_h was two numbers inside one wave.

- `_compute_swing_observables` now mirrors WP-1's arithmetic convention-for-convention, with `_HUB_SPEED_FLOOR_MPS` carrying the WP-1 pin and its branch head (`4bcd8cfa39`) in a comment; the post-merge follow-up replaces the mirror with an import of the shared module, since `#16028` is still unmerged and cannot be imported from this branch.
- The only intentional divergence is failure handling: WP-1 rejects a degenerate _input_, while a Monte Carlo draw whose shaft collapses or whose hub never moves returns `None` so the draw is dropped under the registered draw-loss budget instead of aborting the propagation.
- `test_cf_cp_swing_geometry_parity_16012.py` pins parity against a verbatim transcription of WP-1's arithmetic on four fixtures (rel 1e-12), proves the superseded arithmetic would have failed the same pin, and keeps degenerate draws rejected.

## Superseded Tautological Assertions Replaced With Falsifiable Ones (#16012)

Review finding 3 objects that an assertion which cannot fail certifies nothing. The closure gate itself landed at `980379181d`, but two of its test-side companions had been rewritten into the same class: `percentile(2.5) <= percentile(97.5)` is ordered by construction for any input, and `share = W_hub / (|W_hub| + |W_wrist|)` always lands inside [-1, 1], so `-1 <= share <= 1` could not fail either.

- `test_work_ledger_resolved_and_floor` asserts the audited quantity instead of the bound. The review's second measured case (`P_hub=50`, `P_wrist=-50`, `KE=100*t`, a 200 J miss) is now required to report `residual_fraction == 1.0`, `status == "closure_violation"` and `qualifies is False`; a hub-negative fixture pins `work_share_hub == -0.6`, making the sign part of the contract.
- `test_draw_quantile_bracket_tracks_the_noise` anchors the bracket to the draws it summarises: zero position noise collapses the width to 0.0 and coarser noise widens it monotonically. The naming test now uses a strict `<`.
- Falsifiability was measured, not claimed. Restoring the pre-review status decision fails 5 tests; dropping the share sign fails the ledger suite, where the superseded bound passed it 5/5; a fixed-width bracket that ignores the draws fails the gate suite, where the superseded ordering assertion passed it 18/18.
- The `_arc` trajectory builder is now shared by the three WP-2 propagation tests instead of being restated inline in each.

## Audit Statuses Are Derived Inside the Record, Not Only the Builder (#16012)

Re-deriving the declared summaries made the guards honest about the primitives they read, but two verdicts still rested on inputs nothing bounded, and the resolution floor was enforced only on the path that happened to call the builder.

- `InverseDynamicsWorkAudit.__post_init__` now recomputes `status` through `_work_status`, the same helper the builder uses, so the registered `work_floor_j` binds the artifact: hand-building `denominator_j = 0.99` with `status = "resolved"` was accepted as a qualifying audit for data the builder reports as `below_resolution_floor`. The reverse direction is closed too, so a 150 J miss can no longer be filed under `below_resolution_floor` and disappear.
- `FailedAttritionReport` refuses negative trial counts. `passed_trials = 11` beside `failed_trials = -1` satisfied the existing sum check, so the recomputed `attrition_rate` came out at `-0.1`, landed inside both budgets, and published a `qualified` verdict for an impossible cohort. Per-golfer rates are likewise confined to [0, 1], the range an attrition rate is defined on.
- Seven cases were written red first; deleting or inverting any of the five budget branches, reverting the share recomputation to `resolved`-only, or loosening `_DERIVATION_RTOL` fails at least one of them (8/8 mutants caught). Two accepted-boundary cases keep the guards falsifiable rather than absolute: a ledger sitting exactly on the floor still qualifies, and rates of 0.0 and 1.0 still construct.

## Qualification Gates Bound to the Cohort They Audit (#16012)

Re-deriving the summaries inside each record made those records honest about their own fields, but the attrition _cohort_ was still taken on trust, and the closure verdict still read the stored pair rather than the primitives behind it.

- `audit_failed_attrition` now refuses a repeated `trial_id`. The builder counted every record it was handed, so repeating a passed-trial id inflated the aggregate denominator and the per-golfer denominators the imbalance verdict reads. Measured on one fixed fifteen-trial cohort: `attrition_exceeds_budget` (rate 0.333, imbalance 0.5) as supplied, `qualified` (rate 0.0435, imbalance 0.0455) after g1's five passed ids were repeated a hundred times — a qualification gate turned inside out through the documented public entry point.
- `reason_counts` is validated as a partition of `failed_trials`: non-empty string labels, non-negative integer counts, and an exact sum. `qualifies` never read that field, which is why it had been treated as cosmetic, but the report publishes it and a qualified record could previously state 500 invented failures beside `failed_trials = 0`.
- `InverseDynamicsWorkAudit` now decides `status` from the derived residual and denominator instead of the declared ones. A declaration only has to agree with the derived value to `_DERIVATION_RTOL`, which is enough to straddle a threshold: `denominator_j = 1.00000000005` beside a true `0.99999999995` filed a sub-floor ledger as `resolved` while contradicting the module's own docstring.
- Twelve cases written red first, and every one of six mutants killed: dropping the duplicate-id refusal, the partition sum, either entry check, or reading the declared pair for the verdict, plus loosening `_DERIVATION_RTOL`. Two accepted-boundary cases keep the partition guard falsifiable rather than absolute, and the shipped builders still construct.
- Still open, recorded for the exact-head reviewer rather than papered over: `per_golfer_attrition` remains caller-supplied, so `max_golfer_imbalance` cannot be re-derived without per-golfer trial counts in the record. A hand-built report with truthful aggregates (105 trials, 5 failed) and a uniform rate map returns `qualified` where the builder returns `golfer_imbalance_exceeds_budget`. Closing it needs a constructor change, which this PR does not make while WP-3 #16013 is in flight; the five CF/CP budgets likewise still live in the module-local `PREREGISTERED_CF_CP_TOLERANCES`, and #16013 registers a `work_denominator_floor_j` of 10.0 J against this module's 1.0 J, so one governed value has to be chosen by the epic panel.
