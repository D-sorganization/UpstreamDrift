# UD-G-12: Test the Rust Finite-Difference Crate Against Production Code or Retire the Parity Claim

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-12`                                                                                                            |
| Severity                 | Low                                                                                                                  |
| Category                 | validation-gap                                                                                                       |
| Auditor Confidence       | Confirmed-By-Reading                                                                                                 |
| Independent Verification | Not independently re-verified                                                                                        |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |
| Suggested Issue Template | Bug                                                                                                                  |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                |
| Size                     | S                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 3                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | None                                                                                                                 |
| Shares Files With        | `UD-B-09`, `UD-I-21`, `UD-O-06`, `UD-P-05`, `UD-Q-07`, `UD-R-10`, `UD-R-11`                                          |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | None found.                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Locations

- `Cargo.toml`
- `pyproject.toml` (lines 136)
- `rust_core/upstream-motion-matching/src/finite_diff.rs` (lines 4-5)
- `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py` (lines 126, 91-131)
- `tests/unit/motion_pipeline/test_rust_finite_diff_parity.py` (lines 22, 74)

## Problem

The crate documents itself as the Rust twin of `PinocchioInverseDynMatchingSolver._finite_difference` at "lines 85-110". The Python parity test does not call that function. It compares the Rust result with a copy of the algorithm defined inside the test file, and it is skipped when the wheel is not built. The production function has since moved, supports non-uniform timestamps, and accelerates through a different crate (`upstream_pinocchio_id`). No module under `src/` imports `upstream_motion_matching`.

## Evidence

- `finite_diff.rs:4–5`: "`src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py` lines 85-110 (`PinocchioInverseDynMatchingSolver._finite_difference`)".
- `test_rust_finite_diff_parity.py:22`: `def _python_finite_difference(` (test-local); line 74: `pytest.importorskip(`.
- `inverse_dyn_pinocchio.py:126`: `else _rust_pin_id.compute_qdot(q_c, t_c)`.
- `grep -rn "upstream_motion_matching" src` returns nothing.

Refutation attempts: confirmed the Rust stencils themselves are correct for a uniform step (see Verified Correct), so this is a traceability gap and not a numerical error.

## Why It Is Wrong

A parity test that compares two copies maintained by the same change cannot detect the production code drifting away from either. The "Python versus Rust agreement" the crate documents is agreement with a function that no longer has that shape.

## Impact

Low today, because nothing consumes the crate. The risk is that it is wired in later on the strength of a parity claim that was never made against production behaviour (non-uniform time steps in particular).

## Fix Specification

1. Decide with the owner whether the crate stays. If it has no planned consumer, remove it from the `rust` extra in `pyproject.toml:136` and mark the crate experimental in its `Cargo.toml` description and module docs.
2. If it stays, change the parity test to import the production fallback (the pure-Python branch of `_finite_difference`, extracted into a module-level function that needs no Pinocchio import) and compare against that, on uniform timestamps, and add a test asserting the Rust entry point rejects or correctly handles non-uniform timestamps.
3. Replace the stale line reference in `finite_diff.rs` with the function name only.
4. Do **not** delete the Rust-side unit tests; they are correct.

## Tests to Add

- The parity test described in step 2, plus a non-uniform-timestamp case.

## Acceptance Criteria

- [ ] The parity test fails if the production Python scheme changes.
- [ ] The crate's documentation names no stale line numbers.

## Size and Dependencies

S. None.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
