# UD-Q-04: Make the "Nightly Cross-Engine Validation" Workflow Run Engines, and Close the Engine-Floor Fall-Through

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-Q-04`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | validation-gap                                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-Q](../domains/UD-Q.md) — Scientific Governance: Design Manual, SPEC, Ledgers and Validation Evidence Versus Code |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | M                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | None                                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | New. Related in kind to F-UD-013.                                                                                    |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `.github/workflows/cross-engine-equivalence.yml`
- `.github/workflows/nightly-cross-engine.yml` (lines 7-8)
- `README.md` (lines 357)
- `SPEC.md` (lines 2228)
- `docs/operations/tier-policy.md`
- `docs/testing/integration-testing-strategy.md` (lines 148-157)
- `docs/validation/cross_engine_v1.md`
- `src/shared/python/engine_core/engine_lane_guard.py` (lines 235)
- `tests/cross_engine/test_mujoco_vs_pinocchio.py`
- `tests/cross_engine/test_pinocchio_mujoco_rnea_jacobian_parity.py`
- `tests/cross_engine/test_total_mass_parity.py`
- `tests/integration/test_cross_engine_validation.py` (lines 3-4)
- `tests/motion_matching/test_cross_engine_equivalence.py`

## Problem

README, SPEC and the tier policy say Drake and Pinocchio are held to "Nightly cross-engine validation" and "must
pass nightly". The "Run cross-engine validation tests" step of the workflow of that name runs three test files that
never start a physics engine, on a schedule that is twice weekly, and its engine-floor guard counts those
engine-free tests as Pinocchio coverage.

## Evidence

The workflow header and schedule (`nightly-cross-engine.yml:7-8`, `:19-20`):

```yaml
# Run comprehensive cross-engine validation tests nightly to detect
# drift/divergence between physics engines (MuJoCo, Drake, Pinocchio, Pendulum).
---
# Run at 2 AM UTC daily
- cron: "0 0 * * 0,4"
```

The test file it runs (`test_cross_engine_validation.py:3-4`, `:22-23`, `:29-30`):

```python
Tests the CrossEngineValidator against actual physics engines to ensure
MuJoCo, Drake, and Pinocchio produce consistent results per Guideline M2/P3.
...
class TestCrossEngineValidator:
    """Unit tests for CrossEngineValidator (no engine dependencies)."""
...
        state1 = np.array([1.0, 2.0, 3.0])
        state2 = np.array([1.0000001, 2.0000001, 3.0000001])  # 1e-7 deviation
```

The floor guard (`engine_lane_guard.py:235`):

```python
    target_tcs = matched if (matched or has_other_engine) else [tc for tc, _ in all_tcs]
```

When no test case name mentions any engine, every test case is counted for the requested engine.

Reproduction: the three files were run with `pytest -c /dev/null --noconftest` (the repository conftest cannot
import without the vendored submodule), on a machine where `pydrake` and `opensim` are not importable:

```text
26 passed in 0.55s
Lane 'pinocchio' passed floor check: 26 executed (passed=26, failed=0, skipped=0).
Lane 'drake' passed floor check: 26 executed (passed=26, failed=0, skipped=0).
Lane 'opensim' passed floor check: 26 executed (passed=26, failed=0, skipped=0).
pydrake importable: False | opensim importable: False
```

The dashboard job is a placeholder (`:368-376`, "Dashboard generation placeholder").

Refutation attempt: the workflow has two other engine-touching steps. "Verify native engine imports" (`:163-170`)
proves the engines import. "Run OpenSim spine lane" (`:197-210`) runs `tests/opensim/spine` against OpenSim, which
is an Experimental-tier engine. Neither compares Drake or Pinocchio output with another engine. Real cross-engine
comparison exists in a different workflow: `cross-engine-equivalence.yml` runs the gravity-only grip-agreement gate
(`docs/testing/integration-testing-strategy.md:148-157`). That is not the nightly workflow the tier table cites,
and the same document records the actuated six-engine gate as "not authorized".
`docs/validation/cross_engine_v1.md` reports zero comparisons.

## Why It Is Wrong

The validation named in three policy documents compares hand-written NumPy arrays labelled "MuJoCo" and "Drake".
A regression in the Drake or Pinocchio adapters cannot fail it. `SPEC.md:2246` marks "Cross-engine validation and
reports" as ✅ while `SPEC.md:2738` says dynamics comparison is "still in development".

## Impact

Extended-tier engines have weaker automated numerical validation than the tier policy states. The floor guard,
added (#14948) to stop a lane passing with zero engine tests, is fail-open for exactly that case.

## Fix Specification

1. In `engine_lane_guard._accumulate_xml_engine_counts`, delete the fall-through: use `target_tcs = matched`. When
   `matched` is empty, `verify_junit_engine_floor` must return a failing report ("no test case attributed to engine").
2. In `nightly-cross-engine.yml`, add to the pytest invocation the tests that execute engines:
   `tests/motion_matching/test_cross_engine_equivalence.py`, `tests/cross_engine/test_mujoco_vs_pinocchio.py`,
   `tests/cross_engine/test_pinocchio_mujoco_rnea_jacobian_parity.py`, `tests/cross_engine/test_total_mass_parity.py`.
   Run the floor check for `drake` as well as `pinocchio`.
3. Correct the schedule comment to match the cron, or change the cron to `0 2 * * *` if nightly is intended. Record
   the choice in `docs/operations/tier-policy.md`.
4. Fix the module docstring of `tests/integration/test_cross_engine_validation.py:3-4` to say it tests the
   validator only.
5. In `README.md:357` and `SPEC.md:2228,2246` state what the scheduled lane compares (gravity-only grip agreement,
   RNEA/Jacobian parity) and at what tolerance. Change F6 to 🔄 until an actuated comparison runs.
6. Remove the dashboard placeholder step or open a tracked issue and reference it.

## Tests to Add

- `engine_lane_guard`: a JUnit file with only engine-free test names fails the floor for every engine.
- A workflow-contract test (next to `tests/ci/test_nightly_cross_engine_workflow.py`) asserting the nightly pytest
  command includes at least one path under `tests/cross_engine/` or `tests/motion_matching/`.

## Acceptance Criteria

- [ ] `check_engine_test_floor.py --engine drake` exits non-zero on the JUnit produced by the three current files.
- [ ] The scheduled run executes at least one test that imports `pydrake` and one that imports `pinocchio`.
- [ ] README, SPEC and tier policy use the same schedule and the same description of what is compared.

## Size and Dependencies

M. Step 1 may turn other lanes red where the floor was passing by fall-through; run the floor check against each
lane's JUnit before merging.

---

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
