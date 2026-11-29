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
