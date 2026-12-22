# UD-H-11: Fail the Club-Only Acceptance Gates When Their Inputs Are Missing or Infinite

| Field                    | Value                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-H-11`                                                                                             |
| Severity                 | Medium                                                                                                |
| Category                 | validation-gap                                                                                        |
| Auditor Confidence       | Confirmed-By-Reading                                                                                  |
| Independent Verification | Not independently re-verified                                                                         |
| Domain                   | [UD-H](../domains/UD-H.md) — Motion Matching Pipeline, Club-Only Matching, Loaders and Matching Tools |
| Suggested Issue Template | Bug                                                                                                   |
| Suggested Labels         | `bug`, `needs-triage`                                                                                 |
| Size                     | S                                                                                                     |
| Suggested Assignee       | Low-level agent                                                                                       |
| Wave                     | 2                                                                                                     |
| Depends On               | None                                                                                                  |
| Related                  | None                                                                                                  |
| Shares Files With        | None                                                                                                  |
| Owner Decision Needed    | No                                                                                                    |
| Prior Coverage           | none                                                                                                  |
| Baseline Commit          | `06eb3654b6e3`                                                                                        |

## Locations

- `src/shared/python/motion_matching/club_only/acceptance.py` (lines 247-266, 279-294)
- `src/shared/python/motion_matching/club_only/ambiguity.py` (lines 37-48)
- `src/shared/python/motion_matching/club_only/canonical_v2_ik.py`
- `src/shared/python/motion_matching/club_only/priors.py` (lines 101)
- `src/shared/python/motion_matching/club_only/profiles.py` (lines 50, 60, 87, 87-96)

## Problem

The club-only acceptance evaluator appends a gate only when both the threshold and the measured value
exist. A profile that sets `max_speed_error_m_s` is satisfied by a residual report that omits the speed
error; the closure gate disappears when no candidate reports a closure residual. Threshold validation
uses `value != value or value < 0.0`, which rejects NaN but accepts `inf`, so an infinite threshold
passes validation and can never fail. `PhysicalProfile.max_penetration_m` is stored and serialised but
no gate reads it.

## Evidence

`acceptance.py:247` and `:257`:

```python
    if obs.max_speed_error_m_s is not None and residual.speed_error_m_s is not None:
    ...
    if obs.max_phase_error_s is not None and residual.phase_error_s is not None:
```

`acceptance.py:284-285`: `closure = max(closures) if closures else None` / `if closure is not None:`.

`profiles.py:50`: `if value != value or value < 0.0:  # NaN check without math import` with the message
`"{name} must be finite and >= 0"`.

`grep -n max_penetration_m club_only/*.py` finds the field in `profiles.py:87,94,102,187`,
`priors.py:101` (a text label) and an unrelated IK weight in `canonical_v2_ik.py`; `acceptance.py` has no
reference.

## Why It Is Wrong

A required gate with no measurement is "not evaluated", which must not count as passed. `inf` is not
finite, contrary to the error text.

## Impact

A candidate with no speed, phase or closure evidence can be qualified against a profile that demands
them. The layer is labelled exploratory in its own docstrings, so this is not yet a shipped verdict.

## Fix Specification

1. In `_observation_gates` and `_physical_gates`, when the profile sets a threshold and the measurement
   is `None`, append `_gate(name, threshold=…, measured=None, passed=False, reason="required metric missing")`
   (extend `_gate`/`QualificationGateResult` to allow `measured=None` if it does not already).
2. Add a penetration gate: read `residual.unweighted_physical.get("max_penetration_m")`, compare with
   `profile.physical.max_penetration_m`, missing → failed.
3. Replace the self-inequality NaN checks (`profiles.py:50`, `:60`, `:96`; `ambiguity.py:37-48`, where
   `measured_residual_m`, `prior_score` and `closure_residual_m` are tested the same way) with
   `not math.isfinite(value) or value < 0.0`.
4. Do not add defaults for missing metrics.

## Tests to Add

`tests/unit/motion_matching/club_only/test_acceptance_fail_closed.py`:
`test_missing_speed_error_fails_gate`, `test_missing_closure_fails_gate`,
`test_penetration_gate_is_evaluated`, `test_infinite_threshold_rejected` (constructing
`ObservationProfile(max_grip_position_rmse_m=float("inf"), …)` raises `ValueError`).

## Acceptance Criteria

- [ ] Every non-`None` profile threshold produces exactly one gate result, whatever the residual report contains.
- [ ] `max_penetration_m` is read by `acceptance.py`.
- [ ] `float("inf")` is rejected by every profile validator.

## Size and Dependencies

S. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
