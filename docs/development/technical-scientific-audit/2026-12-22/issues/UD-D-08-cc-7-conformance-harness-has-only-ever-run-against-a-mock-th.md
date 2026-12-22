# UD-D-08: CC-7 Conformance Harness Has Only Ever Run Against a Mock That Echoes the Reference

| Field                    | Value                                                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Audit ID                 | `UD-D-08`                                                                                                    |
| Severity                 | Medium                                                                                                       |
| Category                 | docs-vs-code                                                                                                 |
| Auditor Confidence       | Confirmed-By-Reading                                                                                         |
| Independent Verification | Not independently re-verified                                                                                |
| Domain                   | [UD-D](../domains/UD-D.md) — Pinocchio and Drake Engine Layers, Engine Protocol and Cross-Engine Consistency |
| Suggested Issue Template | Bug                                                                                                          |
| Suggested Labels         | `bug`, `needs-triage`                                                                                        |
| Size                     | L                                                                                                            |
| Suggested Assignee       | Senior agent or interactive session                                                                          |
| Wave                     | 2                                                                                                            |
| Depends On               | `UD-D-03`, `UD-D-04`                                                                                         |
| Related                  | None                                                                                                         |
| Shares Files With        | `UD-D-09`                                                                                                    |
| Owner Decision Needed    | No                                                                                                           |
| Prior Coverage           | README (2026-10-16) lists the 5 mm equivalence gate as "Skip-prone"; this specific gap is new.               |
| Baseline Commit          | `06eb3654b6e3`                                                                                               |

## Locations

- `docs/validation/cross_engine_v1.md`
- `scripts/ci/require_junit_test_passed.py`
- `src/engines/CROSS_ENGINE_PARITY_SPEC.md`
- `src/shared/python/engine_core/cross_engine_validator.py`
- `tests/integration/cross_engine/test_conformance_harness.py` (lines 48-71)

## Problem

The spec states that every adapter touching engine I/O "must pass the CC-7 conformance harness before merge" and
that it "runs five canonical-v2 checks against each registered adapter or stub". In the repository the harness is
instantiated only with `_MockAdapter`, whose FK returns the reference poses themselves and whose inverse and forward
dynamics are the identity map. No class under `src/` implements the adapter protocol the harness needs
(`differential_state`, `exported_mass_properties` have no `src` definitions; `ConformanceReference(` is constructed
only in this test file).

## Evidence

```python
48:     def forward_kinematics(
...
53:         return _reference().fk_poses
...
55:     def inverse_dynamics(
...
62:         return a.copy()
...
64:     def forward_dynamics(
...
71:         return tau.copy()
```

```markdown
276: Every adapter that touches engine I/O must pass the CC-7 conformance harness
277: before merge:
...
284: `src/shared/python/engine_core/cross_engine_validator.py` and runs five
285: canonical-v2 checks against each registered adapter or stub:
```

`docs/validation/cross_engine_v1.md` reports status `blocked_by_closed_unmerged_dependencies`, 0 comparisons, and
says the harness PR was closed unmerged — stale relative to this checkout, where the harness exists.

Refutation attempt: the test file does contain negative cases on mock divergence
(`test_unregistered_divergence_is_hard_failure`, line 224), so the harness logic itself can fail. What cannot fail
is any real engine adapter, because none is ever passed in.

## Why It Is Wrong

A merge gate described as covering "each registered adapter" that executes only a self-referential stub provides no
evidence about MuJoCo, Pinocchio or Drake I/O. The FK check in particular compares the reference to itself.

## Impact

State-remap, FK, ID/FD-consistency and mass-property regressions in a real adapter are not caught by the gate the
spec names. UD-D-01, -03 and -05 all sit behind checks this harness claims to perform
(`inverse_forward_dynamics_consistency`).

## Fix Specification

1. Correct the text first (same PR as any code): in `CROSS_ENGINE_PARITY_SPEC.md` §2.9 state that the harness
   currently runs against stubs only and list which real adapters are wired; regenerate or delete the stale
   `docs/validation/cross_engine_v1.md` status.
2. Add `src/shared/python/engine_core/conformance_adapters.py` with a thin wrapper per engine exposing the harness
   protocol on top of the existing `PhysicsEngine` adapters: `from_canonical` / `to_canonical` (delegate to
   `canonical_state_io`; Drake stays a capability skip), `forward_kinematics(state)` (set state, return body
   positions for the named bodies), `inverse_dynamics(q, v, a)`, `forward_dynamics(q, v, tau)` (use
   `compute_forward_acceleration` from UD-D-04), `exported_mass_properties()`.
3. Parametrize `test_conformance_harness.py` over `[mock, pinocchio, mujoco, drake]` with `requires_*` markers and
   a shared `ConformanceReference` computed from an analytic model (double pendulum closed-form FK and dynamics),
   not from any engine.
4. Add the real-adapter cases to the lane created in UD-D-09 with `require_junit_test_passed.py` guards so a skip
   cannot green it.

## Tests to Add

- The parametrized cases in step 3.
- Mutation guards (engine-free): a mock with a 1 mm FK offset must fail at the registered FK tolerance (see
  UD-D-10); a mock whose `forward_dynamics(inverse_dynamics(a)) = a + 1e-3` must fail.

## Acceptance Criteria

- [ ] `pytest tests/integration/cross_engine/test_conformance_harness.py -m requires_pinocchio` executes ≥ 4 checks
      on the real Pinocchio adapter and passes.
- [ ] Spec §2.9 lists exactly the adapters that are exercised.
- [ ] `inverse_forward_dynamics_consistency` on the damped fixture passes for every wired adapter (needs UD-D-03).

## Size and Dependencies

L. Depends on UD-D-03 and UD-D-04 for the ID/FD check on damped models; the documentation correction is
independent and should land immediately.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
