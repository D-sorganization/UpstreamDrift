# UD-K-11: Remove "From Literature" and Percentage Risk-Reduction Claims That Have No Source

| Field                    | Value                                                                                                                           |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-K-11`                                                                                                                       |
| Severity                 | Medium                                                                                                                          |
| Category                 | docs-vs-code                                                                                                                    |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                            |
| Independent Verification | Not independently re-verified                                                                                                   |
| Domain                   | [UD-K](../domains/UD-K.md) — Biomechanics, Anthropometrics, Joint Angles, Spine, Injury and Lifting                             |
| Suggested Issue Template | Bug                                                                                                                             |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                           |
| Size                     | S                                                                                                                               |
| Suggested Assignee       | Low-level agent                                                                                                                 |
| Wave                     | 2                                                                                                                               |
| Depends On               | None                                                                                                                            |
| Related                  | `UD-K-10`                                                                                                                       |
| Shares Files With        | `UD-K-10`, `UD-K-15`                                                                                                            |
| Owner Decision Needed    | No                                                                                                                              |
| Prior Coverage           | referenced in code as issue #15011 (honesty labels for the spinal analyzer and scorer); these two modules are not covered by it |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                  |

## Locations

- `src/shared/python/injury/heuristic_disclaimers.py` (lines 26-38)
- `src/shared/python/injury/joint_stress.py` (lines 257, 257-261, 91-92)
- `src/shared/python/injury/swing_modifications.py` (lines 277-279, 37-38, 72-77)
- `tests/unit/injury/test_injury_heuristic_honesty.py` (lines 20-78)

## Problem

The injury package went through an honesty pass: the spinal analyzer and the scorer state that their bands are unvalidated engineering defaults. Two sibling modules still present numbers as evidence. `joint_stress.py` labels four limits "(from literature)" with no citation, while two docstrings in the same file say the thresholds "remain unvalidated screening values". `swing_modifications.py` assigns each technique change an "expected risk reduction" and "expected performance impact" in percent, and sums them into `estimated_total_risk_reduction`, with no source and no disclaimer.

## Evidence

`joint_stress.py:257-261`:

```python
    # Joint-specific injury thresholds (from literature)
    HIP_INTERNAL_ROTATION_LIMIT = 45.0  # degrees
    SHOULDER_ELEVATION_LIMIT = 170.0  # degrees
    ELBOW_VALGUS_TORQUE_LIMIT = 35.0  # Nm
    WRIST_ULNAR_DEVIATION_LIMIT = 35.0  # degrees
```

`joint_stress.py:91-92`: `Fixing the sign does not validate the injury heuristic: the risk thresholds` / `in ``JointStressAnalyzer`` remain unvalidated screening values.`

`swing_modifications.py:72-77`:

```python
            name="Reduce X-Factor Stretch",
            target_style=SwingStyle.CLASSIC,
            description="Allow more hip rotation during backswing to reduce "
            "pelvis-thorax separation. This decreases thoracolumbar stress.",
            expected_risk_reduction=25.0,
            expected_performance_impact=-3.0,  # Slight distance loss
```

`swing_modifications.py:277-279`: `plan.estimated_total_risk_reduction = (` / `sum(m.expected_risk_reduction for m in all_mods) * 0.7`.

The honesty test file has six tests; all target `SpinalLoadAnalyzer` and `InjuryRiskScorer`. None covers `JointStressAnalyzer` or `SwingModificationRecommender`.

## Why It Is Wrong

The references listed at the top of `joint_stress.py` (McHardy et al. 2006; Gosheger et al. 2003; Thériault and Lachance 1998) are injury epidemiology reviews; they do not provide a 35 Nm elbow valgus limit or a 45° hip internal-rotation limit for golf. The 35 Nm figure is close to the cadaveric ulnar collateral ligament failure torque often quoted in baseball-pitching research (about 32–35 Nm), which concerns a different loading and population; the file does not say where its number comes from. No study quantifies "25 % injury-risk reduction, 3 % distance loss" for reducing X-factor. Stating such figures as expectations, and adding them, is a claim of clinical effect size that the package elsewhere says it cannot make (`NON_CLINICAL_ENGINEERING_DISCLAIMER`).

## Impact

A consumer of `SwingModificationPlan` sees "estimated total risk reduction 52.5 %" for a three-change plan. A consumer of `JointStressResult.overload_risk` sees a pass/fail against limits described as literature-based. Both are inconsistent with the package's stated position and with the launcher's truthfulness ledger.

## Fix Specification

1. `joint_stress.py:257`: replace the comment with "Unvalidated engineering screening values; not literature injury thresholds (see `heuristic_disclaimers.JOINT_STRESS_HEURISTIC_LIMITATIONS`)". Add that constant to `heuristic_disclaimers.py` and export it. Add a `limitations: str` field on `JointStressResult` (or on the summary returned by `analyze_all_joints`) set to it, as `SpinalLoadResult` does.
2. Rewrite the module docstring's "References" as "Background reading (injury epidemiology; these do not supply the numeric limits below)".
3. `swing_modifications.py`: rename `expected_risk_reduction` to `relative_priority_weight` and `expected_performance_impact` to `assumed_performance_tradeoff_weight`, document both as unitless ordering weights, and remove the `# percentage` comments. Replace `estimated_total_risk_reduction` and `estimated_performance_change` on the plan with `None`-able fields that are not populated, or delete them; keep deprecated read-only properties returning `None` with a `DeprecationWarning` for one release. Add `SWING_MODIFICATION_LIMITATIONS` to `heuristic_disclaimers.py` and attach it to `SwingModificationPlan`.
4. Extend `tests/unit/injury/test_injury_heuristic_honesty.py` with the tests below.
5. Do not invent citations to justify the present numbers.

## Tests to Add

- `test_joint_stress_source_has_no_from_literature_claim` — the module source does not contain "from literature" next to a numeric limit; `JointStressResult` (or the summary) carries the limitations text.
- `test_swing_modification_plan_makes_no_percentage_claim` — the plan exposes no populated percentage of risk reduction; the limitations text is present.

## Acceptance Criteria

- [ ] `rg -n "from literature" src/shared/python/injury` returns nothing.
- [ ] No public field in `injury/` is documented as a percentage change in injury risk.
- [ ] Both modules attach a limitations string, and the honesty tests cover them.

## Size and Dependencies

S (about 90 lines with tests). Pairs with UD-K-10.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
