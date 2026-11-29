---
issue: 16012
summary: "CF/CP WP-2: preregister the work-ledger closure budget, gate the audit on the residual it computes, and give the attrition audit a verdict."
---

## Swing Geometry No Longer Forks WP-1 (#16012)

The exact-head review at `8b78fa88b7` finding 4 measured `_compute_swing_observables` disagreeing with WP-1's `compute_release_observables` on the same fixture (kappa rel 9.9e-3, hub rate 9.7e-3): WP-2 used `_EPS = 1e-9`, default `edge_order=1` gradients and an interior-sample mask where WP-1 uses `HUB_SPEED_FLOOR_MPS = 1e-8`, `edge_order=2` and a full-array mean with stationary samples zero-filled, so "the" kappa_h was two numbers inside one wave.

- `_compute_swing_observables` now mirrors WP-1's arithmetic convention-for-convention, with `_HUB_SPEED_FLOOR_MPS` carrying the WP-1 pin and its branch head (`4bcd8cfa39`) in a comment; the post-merge follow-up replaces the mirror with an import of the shared module, since `#16028` is still unmerged and cannot be imported from this branch.
- The only intentional divergence is failure handling: WP-1 rejects a degenerate _input_, while a Monte Carlo draw whose shaft collapses or whose hub never moves returns `None` so the draw is dropped under the registered draw-loss budget instead of aborting the propagation.
- `test_cf_cp_swing_geometry_parity_16012.py` pins parity against a verbatim transcription of WP-1's arithmetic on four fixtures (rel 1e-12), proves the superseded arithmetic would have failed the same pin, and keeps degenerate draws rejected.
