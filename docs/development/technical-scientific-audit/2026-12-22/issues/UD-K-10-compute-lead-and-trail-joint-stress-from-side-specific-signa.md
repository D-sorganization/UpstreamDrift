# UD-K-10: Compute Lead and Trail Joint Stress From Side-Specific Signals With Dimensionally Consistent Scores

| Field                    | Value                                                                                               |
| ------------------------ | --------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-10`                                                                                           |
| Severity                 | Medium                                                                                              |
| Category                 | implementation-bug                                                                                  |
| Auditor Confidence       | Confirmed-By-Reading                                                                                |
| Independent Verification | Not independently re-verified                                                                       |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting |
| Suggested Issue Template | Bug                                                                                                 |
| Suggested Labels         | `bug`, `needs-triage`                                                                               |
| Size                     | M                                                                                                   |
| Suggested Assignee       | Low-level agent                                                                                     |
| Wave                     | 2                                                                                                   |
| Depends On               | None                                                                                                |
| Related                  | `UD-K-11`                                                                                           |
| Shares Files With        | `UD-K-11`                                                                                           |
| Owner Decision Needed    | No                                                                                                  |
| Prior Coverage           | none                                                                                                |
| Baseline Commit          | `06eb3654b6e3`                                                                                      |

## Locations

- `src/shared/python/injury/joint_stress.py` (lines 316-335, 419-421, 441-452, 498)

## Problem

`JointStressAnalyzer.analyze_all_joints` reports separate lead and trail results for hip, shoulder and elbow. The shoulder and elbow methods read a single un-sided series (`"shoulder_horizontal"`, `"elbow_flexion"`, `"wrist_cock"`) for both sides, so the two results are the same measurement multiplied by a hard-coded constant (1.2 for the trail shoulder, 1.3 for the lead elbow). The hip method does look for side-specific keys first but falls back to generic `hip_rotation` / `hip_flexion` keys for both sides, then multiplies the lead score by 1.2 (`:400-401`). The scores also mix units: joint power divided by 100 is used directly as a 0–100 risk score, and a blend of elbow flexion torque and wrist torque is compared with a valgus torque limit.

## Evidence

`joint_stress.py:419-421`:

```python
        horizontal = joint_angles.get("shoulder_horizontal")
        torque = joint_torques.get("shoulder_horizontal")
        velocity = joint_velocities.get("shoulder_horizontal")
```

`joint_stress.py:441-452`:

```python
        # Rotator cuff loading estimate (simplified)
        # High-velocity rotation with high torque indicates high RC loading
        rc_loading = np.abs(velocity) * np.abs(torque) / 100

        # Risk assessment
        max_rc_loading = np.max(rc_loading)
        if max_rc_loading > 50:
            result.overload_risk = True

        # Trail shoulder has higher stress in most swings
        multiplier = 1.2 if side == JointSide.TRAIL else 1.0
        result.risk_score = min(100, max_rc_loading * multiplier)
```

`joint_stress.py:498`: `valgus_estimate = np.abs(torque) * 0.3 + np.abs(wrist_torque) * 0.5`, compared at `:505` with `ELBOW_VALGUS_TORQUE_LIMIT = 35.0  # Nm`.

## Why It Is Wrong

A per-side result must come from that side's joint. `|omega| * |tau|` is power in watts; dividing by 100 does not make it a percentage, and the 50 threshold has no stated origin. Elbow flexion torque and wrist flexion ("wrist_cock") torque act about the flexion axes; a valgus moment is about the anteroposterior axis of the elbow, and a weighted sum of the other two is not an estimate of it. The fixed multipliers encode a conclusion ("trail shoulder has higher stress") instead of measuring it.

## Impact

Any caller of `analyze_all_joints` receives lead/trail tables that look like bilateral measurements but contain one signal. An asymmetric swing cannot be detected; a symmetric one is reported as 20–30 % asymmetric. No caller exists in `src/` outside `injury/` today.

## Fix Specification

1. Define side-specific input keys, following the prefix pattern the hip method already uses (`hip_lead_rotation`, `hip_trail_rotation` at `:367-369`), and document them in the class docstring: `shoulder_lead_horizontal`, `shoulder_trail_horizontal`, `elbow_lead_flexion`, `elbow_trail_flexion`, `wrist_lead_cock`, `wrist_trail_cock`, `hip_lead_rotation`, `hip_trail_rotation`, `hip_lead_flexion`, `hip_trail_flexion`, and, where an engine can supply it, `elbow_lead_valgus` / `elbow_trail_valgus` torque.
2. In `analyze_shoulder`, `analyze_elbow` and `analyze_hip`, read only the key for the requested side. If it is missing, return the existing "unavailable" result (`_unavailable_if_missing`); do not fall back to an un-sided key. Accept the un-sided key only when the caller passes `side=JointSide.UNSPECIFIED` (add that enum member if absent) and label the result accordingly.
3. Remove the 1.2 and 1.3 multipliers.
4. Shoulder: rename `rc_loading` to `peak_joint_power_w`, store it in watts on the result, and compute `risk_score = min(100, 100 * peak_joint_power_w / SHOULDER_POWER_SCREEN_W)` with a named module constant (`SHOULDER_POWER_SCREEN_W = 5000.0`, which preserves the present "50" threshold as 50 %) and a comment that it is an unvalidated screening value.
5. Elbow: use the `elbow_<side>_valgus` torque when present and compare it with `ELBOW_VALGUS_TORQUE_LIMIT`. When only flexion torques are present, return an unavailable valgus result with reason "valgus moment not supplied"; do not synthesise it from flexion torques.
6. Clamp every `risk_score` to [0, 100] (the hip lead multiplier can exceed 100 today).
7. Update `analyze_all_joints` and the example at the bottom of the file.

## Tests to Add

In `tests/unit/injury/test_unit_joint_stress.py`:

- `test_lead_and_trail_use_their_own_series` — lead shoulder series scaled by 2 relative to trail: lead `peak_torsion` is twice the trail value.
- `test_symmetric_inputs_give_equal_scores` — identical lead and trail series give identical `risk_score`.
- `test_unsided_key_is_not_used_for_sided_result` — only `"shoulder_horizontal"` supplied: lead and trail results are unavailable.
- `test_elbow_without_valgus_torque_is_unavailable`.
- `test_scores_bounded`.

## Acceptance Criteria

- [ ] No per-side result is derived from an un-sided key.
- [ ] No hard-coded lead/trail multiplier remains (`rg -n "1\.2 if side|1\.3 if side" src/shared/python/injury`).
- [ ] Every score is within [0, 100] and each intermediate quantity is stored with its physical unit.

## Size and Dependencies

M (about 200 lines with tests). Do with UD-K-11, which fixes the wording around the same thresholds.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
