# UD-G-14: Resample Target Quaternions on the Sphere and Select the Best Restart From Its Final Loss

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-14`                                                                                                            |
| Severity                 | Low                                                                                                                  |
| Category                 | numerical-method                                                                                                     |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |
| Suggested Issue Template | Physics                                                                                                              |
| Suggested Labels         | `physics`, `needs-triage`                                                                                            |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 3                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | `UD-G-08`                                                                                                            |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | None found. Related in kind to F-UD-017 (resampling) but a different function.                                       |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `src/shared/python/motion_matching/surrogate/invert.py` (lines 162-164, 172-182, 286-287, 387-390)

## Problem

Two small defects in the surrogate inversion. First, when the target has a different length from the surrogate's sequence, the target quaternions are resampled one component at a time with `np.interp` and renormalised, with no check that neighbouring samples lie in the same hemisphere. Second, the best restart is chosen from the loss recorded before the last optimiser step and clamp, and the coefficients returned are those after that step.

## Evidence

```python
# surrogate/invert.py:162–164
        quat_np = _resample_uniform(quat_np, seq_len)
        norms = np.sqrt(np.einsum("...i,...i->...", quat_np, quat_np))[..., np.newaxis]
        quat_np = quat_np / np.maximum(norms, 1.0e-8)
```

```python
# surrogate/invert.py:387–390, 286–287
        optimizer.step()
        if opts.bound_strategy == "clamp":
            clamp_(coeffs, bounds_low_t, bounds_high_t)
        history[:, it] = per_restart_loss.detach().cpu().numpy()
    ...
    final_per_restart = history[:, -1]
    best = int(np.argmin(final_per_restart))
```

`per_restart_loss` is computed before `optimizer.step()`, so `history[:, -1]` is the loss of the coefficients one step earlier than the ones returned.

## Why It Is Wrong

`q` and `−q` are the same rotation. If two adjacent target samples have opposite signs, component-wise interpolation between them passes near the zero vector, and renormalising a near-zero vector yields an arbitrary rotation (the `1e-8` floor only prevents division by zero). The loss is sign-invariant, so a sign-flipped target is otherwise legitimate input. For the restart selection, the reported and selected loss should describe the returned point.

## Impact

Low. The first defect needs both a length mismatch and a sign flip in the target series. The second changes the selected restart only when two restarts are nearly tied.

## Fix Specification

1. Before resampling, make the quaternion series sign-continuous: for each sample, negate it if its dot product with the previous sample is negative. Then interpolate and renormalise (normalised linear interpolation is adequate at these sample spacings), or use `scipy.spatial.transform.Slerp`.
2. Raise `ValueError` if any resampled quaternion has a pre-normalisation norm under 0.5; that indicates the input was not continuous.
3. After the optimisation loop, evaluate the loss once more under `torch.no_grad()` at the final coefficients and select the best restart from that evaluation. Store it as the final history entry or as a separate `final_loss` field.
4. Do **not** change the loss function or the hemisphere convention of the stored target.

## Tests to Add

- A target whose quaternion series is constant but alternates sign every sample, at a length different from `seq_len`: assert the resampled target is the same rotation at every sample (geodesic error under 1e-6 rad).
- A two-restart case with a contrived surrogate in which the last step makes the leader worse: assert the restart with the lower final loss is selected.

## Acceptance Criteria

- [ ] Resampling is invariant to sign flips of the input quaternions.
- [ ] The reported best loss equals the loss of the returned coefficients.

## Size and Dependencies

S. Needs a PyTorch-enabled environment.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
