# UD-C-04: Replace the Tautological Counterfactual `residual` With a Real Oracle Check

| Field                    | Value                                                                  |
| ------------------------ | ---------------------------------------------------------------------- |
| Audit ID                 | `UD-C-04`                                                              |
| Severity                 | Medium                                                                 |
| Category                 | validation-gap                                                         |
| Auditor Confidence       | Confirmed-Reproduced                                                   |
| Independent Verification | Confirmed by independent verifier                                      |
| Domain                   | [UD-C](../domains/UD-C.md) — MuJoCo, MyoSuite and JAXSim Engine Layers |
| Suggested Issue Template | Bug                                                                    |
| Suggested Labels         | `bug`, `needs-triage`                                                  |
| Size                     | S                                                                      |
| Suggested Assignee       | Low-level agent                                                        |
| Wave                     | 2                                                                      |
| Depends On               | None                                                                   |
| Related                  | `UD-C-11`                                                              |
| Shares Files With        | `UD-C-11`                                                              |
| Owner Decision Needed    | No                                                                     |
| Prior Coverage           | referenced in code as issue #16537 (claimed fixed)                     |
| Baseline Commit          | `06eb3654b6e3`                                                         |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Ran on mujoco 3.6.0 and 3.17.0. Corrupting the control component (×-9 + 123) left the ZVCF residual at 4.5e-14, and corrupting the drift component the same way left the ZTCF residual at 4.5e-14. With velocity-feedback actuators, ZTCF + ZVCF missed the observed acceleration by `[71 -126]` (observed norm 139) while both residuals stayed below 1e-13. The residual can only detect errors in the observed-acceleration path. **Severity lowered to Medium:** grep found `CounterfactualAnalyzer` used only by tests. The API and orchestrator use a different `CounterfactualResult` class, so no user-facing result was found to depend on this check. The fix specification is sound.

## Locations

- `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/counterfactuals.py` (lines 256, 52-54, 54)
- `tests/unit/engines/mujoco/test_qacc_oracle_residual_16537.py`

## Problem

`delta_qacc` is defined as `qacc_observed − qacc_counterfactual`, and the residual is then computed from
`qacc_counterfactual + delta_qacc` against the oracle. That sum is `qacc_observed` by construction, so
the residual only tests whether the _observed_ forward solve equals a second forward solve. An error in
the counterfactual component itself — the quantity being reported — can never show up.

## Evidence

`counterfactuals.py:54`: `oracle, never as a tautological 0.0 (#16537)`
`counterfactuals.py:256` and `:357`: `delta_qacc = qacc_observed - qacc_counterfactual`
`../evidence/UD-C/r02_batch.py.txt` A: unmodified `zvcf` residual `8.9e-16`; with `_control_acceleration` monkeypatched to
return `original*37 + 5` (counterfactual `[48.23 -130.95]`, grossly wrong) the residual is still `2.7e-15`.
The existing test only seeds a bug in `_forward_acceleration` (the observed path), which is the one place
the residual can see.

## Why It Is Wrong

`x + (y − x) ≡ y`. A gate that is an identity in the audited quantity cannot fail (brief rubric: "a
validation gate that cannot fail"). Refutation attempt: read `_oracle_residual` (`:124-143`) for an
independent recomputation of the component — it recomputes only the oracle `qacc`.

## Impact

`CounterfactualResult.residual` is presented to callers as evidence that the ZTCF/ZVCF split is correct.
UD-C-11 shows a case where the documented identity `ztcf + zvcf = observed` is violated by 30 % while
both residuals read ~1e-15.

## Fix Specification

1. Compute both components independently in `ztcf()` and `zvcf()`: drift `a_f` from an
   actuation-disabled forward solve at `(q, v)`; control `a_u` from `M(q)⁻¹ qfrc_actuator(q, v, ctrl)`
   (or the same-branch difference for constrained models).
2. Define `residual = ‖qacc_oracle − (a_f + a_u)‖₂`, never using a difference of the two inputs.
3. Keep `delta_acceleration` as a reported convenience, but do not feed it to the residual.
4. For constrained/contact states where superposition does not hold, set `residual = nan` and a
   `superposition_valid=False` flag rather than a small number.

## Tests to Add

- `test_qacc_oracle_residual_16537.py::test_seeded_control_component_bug_fails_zvcf_residual` — patch
  `_control_acceleration` to add 1.0; assert `residual > 0.1`.
- `::test_seeded_drift_component_bug_fails_ztcf_residual` — patch the drift solve likewise.
- `::test_residual_nonzero_for_velocity_dependent_actuator_if_split_inconsistent` — position/velocity
  servo fixture (see UD-C-11).

## Acceptance Criteria

- [ ] Seeding an error in either component raises the residual above tolerance.
- [ ] The docstring claim at `:52-54` is true of the code.

## Size and Dependencies

S–M. Do with UD-C-11.

## Reproduction Scripts

- [`r02_batch.py.txt`](../evidence/UD-C/r02_batch.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
