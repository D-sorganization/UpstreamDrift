# UD-G-15: Make the Clean-Host Release Journey Run a Real Fit Instead of Packaging Invented Results

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-15`                                                                                                            |
| Severity                 | Medium                                                                                                               |
| Category                 | validation-gap                                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Confirmed by independent verifier                                                                                    |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | M                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 2                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | `UD-H-02`, `UD-P-04`                                                                                                 |
| Shares Files With        | None                                                                                                                 |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | none                                                                                                                 |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Found and reproduced by the audit lead while following a lead from the UD-N auditor; no second reviewer has checked it. The journey was run with a text file as the capture for three models and returned a promoted, qualified package with all-zero trajectories each time. A search of `src/`, `scripts/` and the workflows found no caller outside the acceptance test. Rated Medium because the fault affects evidence, not a result shown to a user. Before step 2, confirm that the campaign entry point runs within the 30 s default budget on the fleet runner; if it does not, use step 9.

## Locations

- `src/shared/python/motion_matching/native_release_gate.py` (lines 161-254, 271-276, 295-297, 310-329)
- `tests/acceptance/test_clean_host_release_journey.py` (lines 141-158)

## Problem

`run_clean_host_journey` is described as a "clean-host end-to-end journey: load -> calibrate -> fit -> cancel/resume -> independent replay -> compare -> export -> import -> reopen". It loads, calibrates and fits nothing. The step commented "Pipeline execution: calibrate & fit" calls `_generate_synthetic_baseline`, which returns constants: an RMSE of 0.012 m (driver) or 0.009 m (iron), hashes such as `"11" * 32`, and trajectories that are all zero. The package is stamped `CONVERGED`, `PHYSICALLY_FEASIBLE`, `QUALIFIED` and `PROMOTED`, with `is_synthetic=False`.

## Evidence

```python
# native_release_gate.py:295-297
    # 5. Pipeline execution: calibrate & fit
    opts.storage_dir.mkdir(parents=True, exist_ok=True)
    pkg = _generate_synthetic_baseline(opts.model_id, opts.capture)
```

```python
# native_release_gate.py:253
        is_synthetic=False,
```

`BaselinePackage.__post_init__` forbids exactly this combination: "Synthetic test package cannot have product_promotion set to PROMOTED." The false flag is what lets the package through.

Reproduction (`../evidence/UD-G/t20_release_journey.py.txt`). The capture file is a text file that says "this is a shopping list, not a capture", and the compute budget is 1e-9 s:

```
driven_double_pendulum success: True agreed: True | backend scipy_ode | promotion promoted | qualification qualified | is_synthetic False | rmse 0.012 | max|q|,|tau| 0.0 0.0
full_body_simscape success: True agreed: True | backend pinocchio | promotion promoted | qualification qualified | is_synthetic False | rmse 0.012 | max|q|,|tau| 0.0 0.0
full_body_myosuite success: True agreed: True | backend pinocchio | promotion promoted | qualification qualified | is_synthetic False | rmse 0.012 | max|q|,|tau| 0.0 0.0
files written to storage_dir: []
with is_synthetic=True: Synthetic test package cannot have product_promotion set to PROMOTED.
```

Other checks in the function are equally empty. The corrupt-capture check rejects only a file shorter than 16 bytes or one that contains the literal text `NOT_A_VALID_C3D_HEADER`, which is what the test writes. The missing-engine check fires only when the caller passes `simulate_missing_engine`. The "CLI and UI metrics agreement" compares one constant before and after a file round trip.

## Why It Is Wrong

A journey that never runs the product cannot show that the product works on a clean host. It succeeds for engines that are not installed, and it labels a Simscape or MyoSuite model as a Pinocchio result. `CLAUDE.md` says that a mock-only success is not acceptance evidence.

## Impact

No production code calls the function, so no user sees these packages today. That is why this is Medium. The harm is to evidence: `docs/spec/CHANGELOG_ARCHIVE.md` records pull request #11196 as establishing "clean-installation bounded journeys" for #11103, and the acceptance test for that claim passes on constants. An exported file also looks like a genuine promoted baseline to any reader of the package format.

The second half of the module, `evaluate_release_qualification`, reads real engine receipts and was not found to have this fault.

## Fix Specification

1. Move `_generate_synthetic_baseline` into the test file (which already has a near-identical `_create_synthetic_package`), set `is_synthetic=True` and `product_promotion` to a value other than `PROMOTED`, and use it only for the archive round-trip and tamper tests.
2. In `run_clean_host_journey`, replace step 5 with a real run for `driven_double_pendulum`: call the existing fitting entry point that the package's own `replay_command` names (`src.shared.python.tour_baselines.campaign`), on the committed capture, within `compute_budget_max_s`. Reuse that code; do not write a second fit.
3. For every other model identifier, raise `NativeReleaseGateError` with the text "journey not implemented for <model>" until a real run exists. Never return `success: True` for a model that did not run.
4. Replace the header test with the repository's C3D reader: open the file, and require at least one marker and one frame. Report the reader's error.
5. Replace `simulate_missing_engine` with a real availability probe of the engine the model needs. A test can patch the probe.
6. Compare metrics that were computed twice: the value the fit reported, and a value recomputed from the reopened trajectories and the capture. Remove the comparison of a number with itself.
7. Enforce `compute_budget_max_s`, or delete the field.
8. Do **not** loosen `BaselinePackage` validation, and do **not** change `evaluate_release_qualification`.
9. If step 2 cannot be done in this change, delete `run_clean_host_journey` and its tests, and state in the module docstring that the journey is not yet automated. An absent check is better than one that always passes.

## Tests to Add

- `test_journey_rejects_text_file_as_capture`: a 100-byte text file raises `NativeReleaseGateError`.
- `test_journey_refuses_model_without_runner`: `full_body_simscape` raises when no Simscape runner exists.
- `test_journey_output_is_computed`: the exported `q` is not all zero, and changing the capture changes the reported RMSE.
- `test_journey_respects_budget`: a budget of 1e-9 s raises or reports a timeout.

## Acceptance Criteria

- [ ] No function outside `tests/` builds a `BaselinePackage` from literal metrics.
- [ ] The journey fails when the capture is not a capture and when the engine is absent.
- [ ] The reported RMSE is reproduced from the exported trajectories to 1e-9 m.
- [ ] The change-log claim for #11196 is corrected through a change fragment, not by editing the archived row.

## Size and Dependencies

M for the real run, S for the removal in step 9. No dependencies. Related: UD-H-02 and UD-P-04.

## Reproduction Scripts

- [`t20_release_journey.py.txt`](../evidence/UD-G/t20_release_journey.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
