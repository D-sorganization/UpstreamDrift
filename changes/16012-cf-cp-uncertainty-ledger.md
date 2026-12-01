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
- One limit is recorded rather than papered over: shifting A's failures onto B stays integer-feasible, so the allocation is only as honest as the cohort handed to the builder (see the next section), and the five CF/CP budgets still live in the module-local `PREREGISTERED_CF_CP_TOLERANCES` — #16013 registers a `work_denominator_floor_j` of 10.0 J against this module's 1.0 J, so one governed value has to be chosen by the epic panel.

## Attrition Allocation Is Counted, Not Declared (#16012)

Bounding the cohort inside the builder left the record itself still able to assert a distribution the cohort never had, and the reason this round had been deferred turned out not to hold.

- `FailedAttritionReport` now carries `per_golfer_trials` and `per_golfer_failures` as integer counts, and `per_golfer_attrition` is a read-only property derived from them. Measured at head `25f2006cfde`: `audit_failed_attrition` returned `golfer_imbalance_exceeds_budget` (imbalance 1.0) for five A failures over five A trials beside a clean hundred B trials, while a hand-built report on the same truthful aggregates returned `qualified` stating a 0.0 rate for every golfer next to `failed_trials = 5`. Nothing had connected the map to the counts the same record publishes.
- `_per_golfer_allocation_of`, shared by builder and guard following `_imbalance_of`, requires the two maps to name the same golfers, to sum to `total_trials` and `failed_trials`, and to keep each golfer's failures inside its own trial count. `_count` refuses bools, fractions and floats — a float count means the allocation was back-computed from a rate, which is the laundering path — and blank golfer keys are refused with the rest.
- The verdict now reads the derived pair instead of the stored summaries. A declaration only has to agree with the derived value to `_DERIVATION_RTOL`, and that slack straddles the imbalance budget: rates of 2/5 and 10/100 spread to 0.30000000000000004, over the 0.3 budget, while a declared 0.3 passes the agreement check and still read `qualified`.
- The `[0, 1]` range check on a declared rate map is gone, because `0 <= failures <= trials` makes an out-of-interval rate unrepresentable; keeping it would have left exactly the kind of unfailable assertion review finding 3 objects to. An empty allocation is likewise not special-cased — the sum and key-set guards already refuse it, which the mutation sweep confirmed.
- Sixteen cases cover the change. Fourteen were written red first and all fourteen failed, `test_rate_map_is_no_longer_a_constructor_input` among them with DID NOT RAISE — that failure is the direct measurement of the hole. The other two (the derived-read boundary and the empty allocation) were added after the first sweep, because it showed those two directions were not yet falsifiable. 12/12 mutants then died against a green unmutated control: dropping either sum guard, the key-set guard, the zero-denominator bound, the per-golfer failure bound, the integer check, the sign check, the key check, the imbalance derivation, or reading the declared pair, plus loosening `_DERIVATION_RTOL` and deriving a uniform rate map. That first sweep also killed the redundant empty-allocation branch as a survivor, since removing it changed no verdict. Two accepted-boundary cases keep the guards failable rather than absolute, and the shipped builder still constructs.
- The deferral recorded below was re-checked and does not hold: `cf_cp_inference.py` at #16013's head references none of this module's names and `cf_cp*` is still absent from `main`, so the constructor change breaks no consumer. What remains genuinely open is trial-level provenance — spreading A's failures onto B is integer-feasible, so only the cohort handed to `audit_failed_attrition` can make that allocation honest, which is why the builder stays the supported entry point.

## A Passed Trial Cannot Carry a Failure Reason (#16012)

Every other invariant on the WP-2 artifacts was moved inside the record so a hand-built value could not dodge it, but one check was left in a single caller: `audit_failed_attrition` refused a record that both passed and named a `failure_reason`, while `TrialOutcomeRecord.__post_init__` accepted it. Measured at `77cb32c3d38` before any edit, `TrialOutcomeRecord("t1", "g1", True, "unexpected")` constructed and published an outcome that simultaneously passed and failed for a stated cause — the record type is the surface a cohort is assembled on, so the pair is a property of the record, not of one function that happens to read a list of them.

- The guard now lives in `TrialOutcomeRecord.__post_init__`, where every construction path passes through it.
- The builder's copy was deleted rather than kept as a second line of defence. Re-adding it is a mutant that changes no verdict (measured: the suite is identical with it present), which is precisely the unfailable assertion review finding 3 objects to, and it duplicated knowledge the record already owns.
- No attrition number moves: the builder already kept passed trials out of `reason_counts`, so this closes the record's contract rather than correcting a computed verdict.

## Non-Numeric Input Refuses With the Declared Exception (#16012)

The module has two numeric boundaries and they disagreed. `_finite` refuses a non-number with `ValueError`; `_validate_finite` handed the raw value to `np.isfinite`, so the same input escaped as a numpy `TypeError`. Measured at `77cb32c3d38` through both public entry points: `UncertaintyNoiseConfig(so3_sigma_rad="0.1")` and `audit_inverse_dynamics_work_ledger(..., work_floor_j="1.0")` raised `TypeError: ufunc 'isfinite' not supported`, as did `None`, a list and an arbitrary object.

- `_validate_finite` now coerces through `_finite` before applying its bound, so one definition of "a real, finite number" serves both boundaries and the lower-bound message is unchanged.
- Both paths already refused the input, so nothing that was accepted becomes rejected; what changes is that a caller can actually catch the documented exception.
- Two cases were written red first — `DID NOT RAISE` on the record pair and the raw `TypeError` on the string sigma — and all three guards are falsifiable: dropping the record guard, reverting the coercion, or neutralising the lower bound each fails a test against a green unmutated control.
