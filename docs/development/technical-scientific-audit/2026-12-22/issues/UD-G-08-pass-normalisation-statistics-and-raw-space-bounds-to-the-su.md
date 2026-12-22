# UD-G-08: Pass Normalisation Statistics and Raw-Space Bounds to the Surrogate Inversion in the Hybrid Fit

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-08`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | implementation-bug                                                                                                   |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | `UD-G-14`                                                                                                            |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | None found.                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `src/shared/python/motion_matching/hybrid.py` (lines 245-246)
- `src/shared/python/motion_matching/surrogate/_bounds.py` (lines 50-60)
- `src/shared/python/motion_matching/surrogate/invert.py` (lines 333-338, 333-339, 352, 378)
- `src/shared/python/motion_matching/surrogate/train.py` (lines 431)
- `tests/unit/motion_matching/test_hybrid.py`

## Problem

The surrogate network is always trained on z-scored coefficients. The inversion routine optimises raw coefficients and z-scores them before the network only if the caller passes the normalisation statistics. The hybrid fit, the only caller of the inversion in `src/`, passes neither the statistics nor bounds. The network is therefore fed raw-space search variables as if they were z-scores, and the vector that comes back is handed to the polish step, or returned to the user when polish is skipped, as if it were raw coefficients. A second defect affects any caller that does pass the statistics: the default bounds are `[-3, 3]`, documented as z-score units, but applied to the raw coefficients.

## Evidence

Training always normalises (`surrogate/train.py:431`): `pred = model(zscore_coeffs(coeffs, stats))`.

The inversion's contract (`surrogate/invert.py:333–338`): "If the surrogate was trained with normalization (it is, by default), you must pass the stats from the `TrainedSurrogate` bundle. The Adam optimization runs in _raw_ coefficient space so the bounds remain physically interpretable."

```python
# surrogate/invert.py:352, 378
    low_np, high_np = bounds if bounds is not None else default_bounds(coeff_dim)
    ...
        fed = zscore_coeffs(coeffs, norm_stats) if norm_stats is not None else coeffs
```

```python
# surrogate/_bounds.py:53–54
    The surrogate's training data is z-scored coefficients, so a default
    range of [-3, 3] covers ~99.7% of a unit-normal training distribution.
```

```python
# hybrid.py:245–246
    surrogate_phase = fit_swing_via_surrogate(target, surrogate, opts.invert)
    theta_warm = np.asarray(surrogate_phase.coefficients, dtype=np.float64).reshape(-1)
```

`grep -n "norm_stats\|bounds" src/shared/python/motion_matching/hybrid.py` returns nothing, and the same grep over `tests/unit/motion_matching/test_hybrid.py` returns nothing, so no test exercises the hybrid path with a normalised surrogate.

Refutation attempts: checked whether `SwingSurrogate` carries its own statistics and normalises internally (the statistics live on the separate `TrainedSurrogate` bundle; the inversion takes the bare network); checked for other production callers of `fit_swing_via_surrogate` (only `hybrid.py`); checked for production callers of `fit_swing_hybrid` (none in `src/` or `scripts/`, which is why this is Medium and not High).

## Why It Is Wrong

With statistics `(μ, σ)`, the network's input `z` and the raw coefficient `θ` are related by `z = (θ − μ)/σ`. Feeding `θ` where `z` is expected evaluates the network at a different point for every coefficient whose `μ ≠ 0` or `σ ≠ 1`, and the minimiser found is a minimiser in the wrong variables. In the other case, bounds of `[-3, 3]` on `θ` confine the search to a box that, in z-space, is centred on `−μ/σ` with half-width `3/σ`. That box has no relation to the training distribution it claims to cover, so the extrapolation guard guards the wrong region.

## Impact

A hybrid fit returns a warm start in the wrong coordinate system. When polish runs, it starts from a poor point and may still converge, hiding the defect behind slower convergence. When polish is skipped because the surrogate loss is under tolerance, the wrong-space vector is the result. Any direct caller that follows the docstring and passes `norm_stats` gets a search silently confined to raw `[-3, 3]`.

## Fix Specification

1. Change `fit_swing_hybrid` to accept the `TrainedSurrogate` bundle, or a `norm_stats` argument next to the bare network, and forward `norm_stats` to `fit_swing_via_surrogate`. If the caller passes a bare network and no statistics, require an explicit `assume_unnormalized=True`; otherwise raise `ValueError` explaining that the surrogate is trained on z-scored coefficients.
2. In `fit_swing_via_surrogate`, when `bounds` is `None`:
   1. if `norm_stats` is given, build raw-space bounds as `μ ± 3σ` per dimension from the statistics;
   2. if `norm_stats` is `None`, keep `[-3, 3]` (the variables are then the network's inputs).
3. Correct the docstrings of `default_bounds` and `fit_swing_via_surrogate` to state the space of the bounds in each case.
4. Record `coefficient_space: "raw"` or `"zscore"` on `FitResult` and assert it is `"raw"` in `hybrid.py` before polish.
5. Do **not** move the optimisation into z-space as part of this change; that alters Adam's effective per-coefficient step and belongs in its own, benchmarked change.

## Tests to Add

- In `tests/unit/motion_matching/test_hybrid.py` (PyTorch-gated like its neighbours): a tiny linear surrogate with known weights, trained-style statistics with `μ = 10`, `σ = 2`, and a target generated from a known raw `θ*`. Assert the hybrid warm start is within tolerance of `θ*` in raw space. On the current code it lands near `(θ* − μ)/σ`.
- A test that `fit_swing_hybrid` with a bare network and no statistics raises unless `assume_unnormalized=True`.
- A test that default bounds with `norm_stats` equal `μ ± 3σ`.

## Acceptance Criteria

- [ ] The hybrid path cannot call the surrogate without statistics unless explicitly told the surrogate is unnormalised.
- [ ] Default bounds are in the same space as the optimisation variables in both cases.
- [ ] The new recovery test fails on current code and passes after the change.

## Size and Dependencies

S. No dependencies. Needs a PyTorch-enabled environment to run the tests.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
