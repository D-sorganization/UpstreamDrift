# UD-D-09: No Required Pull-Request Check Executes Real Drake or Pinocchio Adapter Code

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-09`                                                                                                    |
| Severity                 | Medium                                                                                                       |
| Category                 | validation-gap                                                                                               |
| Auditor Confidence       | Confirmed-By-Reading                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Bug                                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                                        |
| Size                     | M                                                                                                            |
| Suggested Assignee       | Owner decision first, then low-level agent                                                                   |
| Wave                     | 2                                                                                                            |
| Depends On               | `UD-D-01`, `UD-D-03`, `UD-D-05`                                                                              |
| Related                  | None                                                                                                         |
| Shares Files With        | `UD-D-08`, `UD-F-13`, `UD-P-03`, `UD-P-04`, `UD-P-05`, `UD-R-19`                                             |
| Owner Decision Needed    | Yes — see Fix Specification                                                                                  |
| Prior Coverage           | Partly acknowledged in-repo (workflow comments, #16701, #11346). The fixture blind spot is new.              |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `.github/workflows/ci-standard.yml` (lines 1491)
- `.github/workflows/cross-engine-equivalence.yml` (lines 380)
- `.github/workflows/heavy-tests-opt-in.yml` (lines 166-167)
- `scripts/ci/require_junit_test_passed.py`
- `tests/engines/drake/test_drake_real_api_parity.py`
- `tests/fixtures/models/double_pendulum.urdf` (lines 95)

## Problem

The unit gate and the every-PR "Canonical Core Conformance Gate" deselect every `requires_<engine>` test. The
real three-engine parity test for bias, ID, drift, ZTCF and gravity runs only in the weekly / manual heavy lane, and
that lane's own comment records that it did not run at all for eight weeks. Independently, the fixture that test
uses has zero damping and no transmissions, so even when it runs it cannot detect UD-D-01, -03 or -05.

## Evidence

`ci-standard.yml:1491`:

```
-m "unit and not slow and not live_simulation and not requires_gl and not requires_drake and not requires_opensim and not requires_mujoco and not requires_pinocchio and not requires_myosui...
```

`cross-engine-equivalence.yml:380`:

```
marker: "not requires_pinocchio and not requires_drake and not requires_jaxsim and not requires_mujoco and not slow and not live_simulation"
```

`heavy-tests-opt-in.yml:166-167`: "Missing this step killed every scheduled heavy run from 2026-10-18 to 2026-12-13
(#16701)." Schedule (line 37): `cron: "0 2 * * 0"`.

`tests/fixtures/models/double_pendulum.urdf:95,130`: `<dynamics damping="0.0" friction="0.0"/>`; 0 transmissions.

## Why It Is Wrong

A change to `drake_physics_engine.py` or `pinocchio_physics_engine.py` can merge with every required check green
while no test imported `pydrake` or `pinocchio`. Mock-based adapter tests cannot detect a wrong number from the
native library.

## Impact

Adapter regressions surface up to a week later, or not at all if the scheduled lane is broken (as happened). The
defects in this report survived partly because the one real parity test uses an undamped, actuator-less model.

## Fix Specification

1. Add a job `adapter-contract` to `cross-engine-equivalence.yml` that runs on `pull_request` **and**
   `merge_group` when the diff touches `src/engines/physics_engines/{drake,pinocchio}/**`,
   `src/shared/python/engine_core/**` or `tests/engines/{drake,pinocchio}/**` (use the repo's existing
   path-filter pattern; do not make an unconditional heavy job).
2. Matrix `engine: [pinocchio, drake]`; install with the same commands the force-overlay lane uses
   (the `install` matrix entries and install step of the `Force Overlay Parity` job); run `python3 -m pytest -o addopts="" tests/engines/<engine> tests/unit/engine_core -m "requires_<engine>" -p no:xvfb --junitxml=...`.
3. Add `require_junit_test_passed.py` guards naming at least: `test_drift_matches_plant_time_derivatives`,
   the damped ID/FD consistency case (UD-D-03) and one Jacobian parity case, so an all-skipped run fails.
4. Add the damped, actuated fixture (UD-D-01) and parametrize `test_drake_real_api_parity.py` over both fixtures.
5. Promoting the job to a required check is a repository-settings change: record it as an owner decision in the PR
   body (`Blocked:` section); do not edit rulesets.
6. Add a scheduled-lane heartbeat: a step in `heavy-tests-opt-in.yml` that fails if zero `requires_drake` tests
   passed (reuse `require_junit_test_passed.py`), so a dead lane is red, not absent.

## Tests to Add

Covered by UD-D-01/-03/-05 test lists; this finding adds the lane and guards, not new assertions.

## Acceptance Criteria

- [ ] A PR that reverts the UD-D-01 fix turns `adapter-contract (drake)` red.
- [ ] An environment where `pydrake` fails to import turns the job red (guard), not green-by-skip.
- [ ] Parity test runs on both the undamped and the damped fixture.

## Size and Dependencies

M. Depends on the tests from UD-D-01 (and later UD-D-03/-05). Required-check promotion needs the repo owner.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
