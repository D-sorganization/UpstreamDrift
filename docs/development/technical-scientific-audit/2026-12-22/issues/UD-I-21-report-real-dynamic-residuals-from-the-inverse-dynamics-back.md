# UD-I-21: Report Real Dynamic Residuals From the Inverse-Dynamics Backend Instead of a Self-Comparison

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-21`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | validation-gap                                                                                                |
| Auditor Confidence       | Confirmed-By-Reading                                                                                          |
| Independent Verification | Not independently re-verified                                                                                 |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Bug                                                                                                           |
| Suggested Labels         | `bug`, `needs-triage`                                                                                         |
| Size                     | M                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | None                                                                                                          |
| Shares Files With        | `UD-B-09`, `UD-G-12`, `UD-O-06`                                                                               |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Locations

- `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py` (lines 425-426)

## Problem

The Pinocchio inverse-dynamics backend fills the result's `residual_report` and `rmse` by comparing the
reference trajectory with itself. Both are zero for every input. The helper is documented as a "residual
force report" but computes joint-angle differences.

## Evidence

`inverse_dyn_pinocchio.py:425-426`:

```python
        residual_report = self._compute_residual_report(reference, reference)
        rmse = self._compute_rmse(reference, reference)
```

`base.py:520-521`, `:528-529`:

```python
        # Compute residual as difference in joint angles
        residuals = []
...
            for ref_q, track_q in zip(ref_frame.q, track_frame.q, strict=True):
                residuals.append(abs(ref_q - track_q))
```

## Why It Is Wrong

In inverse dynamics the quantity called "residual" is the generalised force that must act on the unactuated
root to make the motion dynamically consistent with the measured external loads. It is the standard check on
the result. A report of zero residual and zero RMSE obtained by construction says nothing about the solution
and reads as a perfect one.

## Impact

Consumers that rank or accept matching results by `rmse` or residual statistics see the inverse-dynamics
backend as exact, including when the model is the synthetic point-mass fallback (which the metadata does label
`production_ready: False`).

## Fix Specification

1. In `inverse_dyn_pinocchio.py`, when the model's first joint is a free-flyer, compute from the RNEA output
   the root wrench per frame (first six generalised forces) and report `residual_force_rms_n`,
   `residual_force_max_n`, `residual_moment_rms_nm`, `residual_moment_max_nm`, and whether external forces
   were applied.
2. When the model has a fixed base, set `residual_report = {"status": "not_applicable_fixed_base"}`.
3. Set the tracking RMSE to `0.0` only together with `metadata["rmse_definition"] = "identity_reference"`; if
   the result contract permits `None`, prefer `None`. Check `MotionMatchingResult` and `_validate_result`
   before choosing; do not loosen the validator.
4. Rename the base-class helper to `_compute_tracking_residual_report` and correct its docstring; keep a
   deprecated alias for one release.
5. Update the design-manual QMD entry for the inverse-dynamics pathway in the same change.

## Tests to Add

- Free-flyer two-body model in free fall with no external force → residual force RMS ≈ 0 (< 1e-6 N); the
  same motion held static against gravity without ground reaction → residual force RMS ≈ `m·g` within 1e-6
  relative.
- Fixed-base model → status `not_applicable_fixed_base`.

## Acceptance Criteria

- [ ] No call of the form `f(reference, reference)` remains in the backend.
- [ ] The residual report contains forces and moments in SI units for floating-base models.

## Size and Dependencies

M. Independent of the other findings; touches the motion-matching result contract.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
