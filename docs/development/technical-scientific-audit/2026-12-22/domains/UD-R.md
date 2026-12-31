# UD-R: Findings Still Open From the 2026-10-16 Review

Findings in this domain: 21 (1 High, 13 Medium, 7 Low).

## Auditor Summary

_Written before independent verification. Where a count or severity here differs from the findings table, the table governs._

The review of 2026-10-16 recorded 43 findings. Checked again on the current source, 5 are fixed, 9 are partly fixed, 25 are still
present and 4 are withheld because they concern security. The one Critical finding, an arbitrary file read, is fixed and has regression tests, and so is the ball-flight force
report that came from a different model than the trajectory. Most of the rest has not been touched.

Findings that a new domain also reported are merged into that domain's issue. The findings on this page are the ones no other domain covers.
The complete table, with evidence and the draft issue for each earlier finding, is in
[prior-findings-status.md](../prior-findings-status.md). The security findings
on this page appear only by ID, severity, size and how they were confirmed.

## Coverage Ledger

Reproductions were run for 21 of the 43 findings, a count or command string was produced for 13, and the other 10 were decided by reading;
one finding appears in two groups. Not examined, or only in part:

- the pinned Tools commit: `vendor/ud-tools` was empty, so the sibling checkout stood in for it;
- the test selection made by `tests/conftest.py`, which was read and not run;
- MuJoCo 3.x: version 4.2 was installed, outside the repository's pin;
- Windows and MATLAB behaviour;
- the 18,532 unmarked tests: they were counted, not run, so how many of them fail is unknown.

## Findings

| ID                                                                                             | Severity | Category           | Confidence           | Size | Title                                                                                          |
| ---------------------------------------------------------------------------------------------- | -------- | ------------------ | -------------------- | ---- | ---------------------------------------------------------------------------------------------- |
| [`UD-R-01`](../issues/UD-R-01-security-finding-details-withheld.md)                            | High     | security           | Confirmed-Reproduced | S    | Security Finding (Details Withheld)                                                            |
| [`UD-R-02`](../issues/UD-R-02-convert-free-joint-velocities-between-mujoco-and-pinocchio-c.md) | Medium   | units              | Confirmed-Reproduced | M    | Convert Free-Joint Velocities Between MuJoCo and Pinocchio Conventions in `PinocchioWrapper`   |
| [`UD-R-06`](../issues/UD-R-06-make-narrow-catch-refuse-non-exception-types-and-managed-pop.md) | Medium   | implementation-bug | Confirmed-Reproduced | M    | Make `narrow_catch` Refuse Non-`Exception` Types and `managed_popen` Raise on Timeout          |
| [`UD-R-08`](../issues/UD-R-08-security-finding-details-withheld.md)                            | Medium   | security           | Confirmed-Reproduced | S    | Security Finding (Details Withheld)                                                            |
| [`UD-R-09`](../issues/UD-R-09-give-the-numeric-parity-test-classes-numbers-to-check.md)        | Medium   | validation-gap     | Confirmed-Reproduced | S    | Give the "Numeric Parity" Test Classes Numbers to Check                                        |
| [`UD-R-10`](../issues/UD-R-10-make-claude-md-tell-the-truth-about-f401-f841-and-ratchet-th.md) | Medium   | docs-vs-code       | Confirmed-Reproduced | S    | Make `CLAUDE.md` Tell the Truth About F401/F841 and Ratchet the Real Violation Count           |
| [`UD-R-11`](../issues/UD-R-11-scope-the-ble001-ignore-to-the-files-that-are-really-tools-c.md) | Medium   | docs-vs-code       | Confirmed-Reproduced | M    | Scope the `BLE001` Ignore to the Files That Are Really Tools Child Copies                      |
| [`UD-R-12`](../issues/UD-R-12-make-tests-that-import-pyqt6-skip-not-pass-when-only-the-mag.md) | Medium   | validation-gap     | Confirmed-By-Reading | M    | Make Tests That Import `PyQt6` Skip, Not Pass, When Only the MagicMock Stub Exists             |
| [`UD-R-13`](../issues/UD-R-13-bind-the-design-manual-gate-to-source-hashes-and-register-th.md) | Medium   | validation-gap     | Confirmed-Reproduced | M    | Bind the Design-Manual Gate to Source Hashes and Register the Ball-Flight Calculations         |
| [`UD-R-15`](../issues/UD-R-15-make-the-ratchet-baselines-shrink-when-the-measured-count-sh.md) | Medium   | validation-gap     | Confirmed-Reproduced | S    | Make the Ratchet Baselines Shrink When the Measured Count Shrinks                              |
| [`UD-R-16`](../issues/UD-R-16-give-the-quaternion-to-matrix-helpers-one-normalisation-cont.md) | Medium   | architecture       | Confirmed-Reproduced | S    | Give the Quaternion-to-Matrix Helpers One Normalisation Contract                               |
| [`UD-R-17`](../issues/UD-R-17-remove-black-from-the-remaining-agent-instruction-files-and.md)  | Medium   | docs-vs-code       | Confirmed-By-Reading | S    | Remove `black` From the Remaining Agent Instruction Files and Scan Them in the Formatter Check |
| [`UD-R-18`](../issues/UD-R-18-stop-shadowing-tools-modules-inside-src-shared-python.md)        | Medium   | architecture       | Confirmed-Reproduced | L    | Stop Shadowing Tools Modules Inside `src/shared/python`                                        |
| [`UD-R-19`](../issues/UD-R-19-add-a-dangling-reference-check-for-documentation.md)             | Medium   | docs-vs-code       | Confirmed-Reproduced | M    | Add a Dangling-Reference Check for Documentation                                               |
| [`UD-R-23`](../issues/UD-R-23-compute-small-quaternion-angles-with-atan2-instead-of-acos.md)   | Low      | numerical-method   | Confirmed-Reproduced | S    | Compute Small Quaternion Angles With `atan2` Instead of `acos`                                 |
| [`UD-R-24`](../issues/UD-R-24-accept-every-real-numpy-scalar-in-the-atmosphere-helpers.md)     | Low      | implementation-bug | Confirmed-Reproduced | S    | Accept Every Real NumPy Scalar in the Atmosphere Helpers                                       |
| [`UD-R-25`](../issues/UD-R-25-remove-the-two-costoptions-fields-that-nothing-reads.md)         | Low      | docs-vs-code       | Confirmed-By-Reading | S    | Remove the Two `CostOptions` Fields That Nothing Reads                                         |
| [`UD-R-28`](../issues/UD-R-28-security-finding-details-withheld.md)                            | Low      | security           | Plausible            | S    | Security Finding (Details Withheld)                                                            |
| [`UD-R-29`](../issues/UD-R-29-security-finding-details-withheld.md)                            | Low      | security           | Confirmed-Reproduced | S    | Security Finding (Details Withheld)                                                            |
| [`UD-R-30`](../issues/UD-R-30-evaluate-the-counterfactual-terms-with-one-mass-matrix-per-s.md) | Low      | numerical-method   | Confirmed-Reproduced | S    | Evaluate the Counterfactual Terms With One Mass Matrix per Sample                              |
| [`UD-R-39`](../issues/UD-R-39-guard-the-import-cost-of-the-ztcf-zvcf-module.md)                | Low      | validation-gap     | Confirmed-Reproduced | S    | Guard the Import Cost of the ZTCF/ZVCF Module                                                  |

## Findings Merged or Left Without a Draft Issue

- `UD-R-03` Put the 18,532 Baseline-Unmarked Tests Into a Lane That Can Fail: merged into [`UD-P-04`](../issues/UD-P-04-run-the-whole-selected-test-suite-on-a-blocking-lane-and-rem.md).
- `UD-R-04` Validate the Canonical-v2 Redundant Coordinate by Quaternion Norm, Not by `q[-1] != 0`: merged into [`UD-B-14`](../issues/UD-B-14-test-the-quaternion-block-not-the-last-joint-in-the-ztcf-zvc.md).
- `UD-R-05` Make GRF Angular Impulse Reference-Explicit, Include the Free Moment, and Reject Mismatched COM Trajectories: merged into [`UD-A-06`](../issues/UD-A-06-reference-grf-angular-impulse-to-the-centre-of-mass-and-inte.md).
- `UD-R-07` Return a Validity Mask From `resample_target` and Reject Non-Monotonic Capture Time: merged into [`UD-H-10`](../issues/UD-H-10-refuse-or-mask-missing-samples-instead-of-bridging-and-zero.md).
- `UD-R-14` Reconcile the Industrial-Readiness Ledger and Add a Semantic Consistency Test: merged into [`UD-Q-05`](../issues/UD-Q-05-fix-the-merged-but-blocking-u3-entry-and-enforce-evidence-in.md).
- `UD-R-20` End the Enhanced Simulator's Trajectory at the Ground, Not at the First Sample Below It: merged into [`UD-A-10`](../issues/UD-A-10-make-the-two-default-ball-flight-simulators-agree-viscosity.md).
- `UD-R-21` Use One Air Viscosity in Both Ball Simulators, and Repair the Test the Gravity Fix Left Red: merged into [`UD-A-10`](../issues/UD-A-10-make-the-two-default-ball-flight-simulators-agree-viscosity.md).
- `UD-R-22` Stop the MuJoCo Regressor's Finite Difference From Clipping Small Inertias: merged into [`UD-J-08`](../issues/UD-J-08-compute-the-mujoco-regressor-without-leaving-the-physical-co.md).
- `UD-R-26` Resolve the Five Quarantined `safe_eval` Tests and Empty the Stale Entries: merged into [`UD-P-04`](../issues/UD-P-04-run-the-whole-selected-test-suite-on-a-blocking-lane-and-rem.md).
- `UD-R-27` Test `PinocchioWrapper` Energy Against a Known Value: merged into [`UD-R-02`](../issues/UD-R-02-convert-free-joint-velocities-between-mujoco-and-pinocchio-c.md).
- `UD-R-31` Integrate Spin Decay the Same Way in Both Ball Simulators and Tighten the Agreement Test: merged into [`UD-A-10`](../issues/UD-A-10-make-the-two-default-ball-flight-simulators-agree-viscosity.md).
- `UD-R-38` Derive the Readiness Ledgers' `release_status`: merged into [`UD-Q-05`](../issues/UD-Q-05-fix-the-merged-but-blocking-u3-entry-and-enforce-evidence-in.md).
- `UD-R-32` Merge the Two Version-Consistency Checkers and Set a Limit on Checker Growth: no draft issue. Housekeeping item from the 2026-10-16 review. It is still open, but the fleet rules tell agents not to open cleanup issues for existing gaps, so it is listed in prior-findings-status.md and has no draft issue.
- `UD-R-33` Give File-Size Exceptions a Numeric Ceiling and Drop the Second, Looser Check: no draft issue. Housekeeping item from the 2026-10-16 review. It is still open, but the fleet rules tell agents not to open cleanup issues for existing gaps, so it is listed in prior-findings-status.md and has no draft issue.
- `UD-R-34` Replace the Invalid `# noqa: gui-thread/ok` Marker: no draft issue. Housekeeping item from the 2026-10-16 review. It is still open, but the fleet rules tell agents not to open cleanup issues for existing gaps, so it is listed in prior-findings-status.md and has no draft issue.
- `UD-R-35` Run the Windows Hooks on a Supported Python Version: no draft issue. Housekeeping item from the 2026-10-16 review. It is still open, but the fleet rules tell agents not to open cleanup issues for existing gaps, so it is listed in prior-findings-status.md and has no draft issue.
- `UD-R-36` Stop Adding Large Binary Artifacts to Git: no draft issue. Housekeeping item from the 2026-10-16 review. It is still open, but the fleet rules tell agents not to open cleanup issues for existing gaps, so it is listed in prior-findings-status.md and has no draft issue.
- `UD-R-37` Prevent New Paths With Spaces Under `src`: no draft issue. Housekeeping item from the 2026-10-16 review. It is still open, but the fleet rules tell agents not to open cleanup issues for existing gaps, so it is listed in prior-findings-status.md and has no draft issue.
