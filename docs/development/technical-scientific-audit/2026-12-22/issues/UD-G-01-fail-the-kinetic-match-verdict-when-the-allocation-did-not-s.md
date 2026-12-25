# UD-G-01: Fail the Kinetic-Match Verdict When the Allocation Did Not Solve

| Field                    | Value                                                                                                                           |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-01`                                                                                                                       |
| Severity                 | High                                                                                                                            |
| Category                 | implementation-bug                                                                                                              |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                            |
| Independent Verification | Confirmed by independent verifier                                                                                               |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals)            |
| Suggested Issue Template | Bug                                                                                                                             |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                           |
| Size                     | S                                                                                                                               |
| Suggested Assignee       | Low-level agent                                                                                                                 |
| Wave                     | 1                                                                                                                               |
| Depends On               | None                                                                                                                            |
| Related                  | `UD-G-04`                                                                                                                       |
| Shares Files With        | `UD-G-04`, `UD-G-05`, `UD-G-06`, `UD-G-09`, `UD-G-10`                                                                           |
| Owner Decision Needed    | No                                                                                                                              |
| Prior Coverage           | None found. The 2026-12-18 critique covers the tracked method's closure drift (see UD-G-10), not the default allocation method. |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                  |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

The defect occurs on real data, not only with an injected failure. I ran the committed captured IK trajectory (`evidence/ground_support/ik_trajectory.npz`, 1.10–1.50 s) through the module's own filtering, closure, projection, allocation and receipt functions. The solver returned "infeasible" on 7 of 72 frames, all between 1.294 and 1.333 s, around ball impact. Each failed frame carries exactly zero joint torque, and the maximum equilibrium residual is 6,592. The receipt does not mention a failure; its "implausible" verdict comes only from limits exceeded on other frames. A window holding just the first failed frame reads `plausible`, with a 0 N m peak torque and a residual of 2,008. The method is the default for the CLI, the agent API and the GUI dialog. Fix note: `InputBundle` rejects non-finite efforts (`same_input/bundle.py:90–92`), so step 4 must take its "raise" branch, or the bundle contract must change too.

## Locations

- `docs/motion_pipeline/kinetic_match.md` (lines 79-87)
- `src/config/kinetic_match.json`
- `src/shared/python/motion_matching/contact_force_allocator.py` (lines 6, 768-781)
- `src/shared/python/motion_matching/kinetic_hud_provenance.py`
- `src/shared/python/motion_matching/kinetic_match.py` (lines 295-307, 316-353, 768-787)
- `src/shared/python/motion_matching/multi_engine_torque_allocator.py` (lines 830-890, 854-855)

## Problem

The default kinetic-match method (`inverse_dynamics_allocation`) decides "plausible" or "implausible" from three peaks only: grip force, joint torque and root residual force. It never reads whether the allocation solved. When the conic solver fails on a frame, the allocator returns an all-zero solution with `success=False`. Zero torques, zero grip force and zero root slack sit under every limit, so a run in which every frame failed is reported as plausible, and its all-zero efforts are written to the bundle as the matched forces.

## Evidence

The allocator's failure path returns zeros:

```python
# contact_force_allocator.py:768–781
    solver_converged = res.status is SolveStatus.OPTIMAL
    if not solver_converged:
        logger.warning(
            "Contact force allocation not solved (%s %s); returning the "
            "zero iterate with success=False",
            res.status.value,
            res.reason,
        )
    ...
    y_sol: np.ndarray = (
        res.x if solver_converged and res.x is not None else np.zeros(n_total_vars)
    )
```

`allocate_trajectory` aggregates the flag (`multi_engine_torque_allocator.py:854–855`, `890`: `success=all_success`). The kinetic match then drops it. `_body_view` copies only five fields:

```python
# kinetic_match.py:299–307
    fields = {
        name: getattr(result, name)
        for name in ("time_s", "lambda_grip", "delta_tau_root")
    }
    return SimpleNamespace(
        tau_actuated=tau,
        max_equilibrium_residual=result.max_equilibrium_residual,
        **fields,
    )
```

and `_receipt` records the equilibrium residual without testing it:

```python
# kinetic_match.py:350–352
        "max_equilibrium_residual": float(result.max_equilibrium_residual),
        "verdict": "implausible" if reasons else "plausible",
        "reasons": reasons,
```

Reproduction, using the repository's own unit-test harness (stub adapter, injected allocation result, real `kinetic_match()` and `_receipt()`):

```python
"""UD-G repro A/B: what the inverse-dynamics kinetic-match receipt does NOT gate.

Harness = the repo's own unit-test harness (tests/unit/motion_matching/
test_kinetic_match_15685.py: stub adapter + injected `allocate`), so only the
receipt/verdict logic of kinetic_match.py is exercised.
"""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from src.shared.python.motion_matching import kinetic_match as km

ORDER = ("rx", "ry", "rz", "r1", "r2", "r3", "a", "b", "c")
NATIVE = ("rx", "ry", "rz", "r1", "r2", "r3", "c", "a", "b")

class _Adapter:
    coordinate_order = NATIVE
    nv = 9
    actuated_indices = (6, 7, 8)
    def compute_mass_and_bias(self, q, v):
        return np.diag(np.arange(1.0, 10.0)), np.zeros(9)
    def compute_grip_jacobian(self, q):
        jac = np.zeros((2, 9)); jac[0, 6], jac[0, 7] = 1.0, -1.0; jac[1, 3] = 1.0
        return jac
    def compute_closure_drift(self, q, v):
        return np.zeros(2)

def _close_pose(q):
    closed = np.array(q, dtype=float); gap = abs(closed[8] - closed[6]); closed[8] = closed[6]
    return closed, gap

def _bundle(frames=40, dt=0.01):
    t = np.arange(frames) * dt
    q = np.zeros((frames, 9)); q[:, 6] = np.sin(t); q[:, 8] = 0.5 * t
    return SimpleNamespace(coordinate_order=ORDER, spec_order=NATIVE, dt_s=dt, reference_q=q,
                           efforts=np.zeros((frames - 1, 9)), provenance={"impact_time_s": 0.2})

def run(label, allocate):
    out, r = km.kinetic_match(_bundle(), km.load_settings(), _Adapter(), allocate, _close_pose)
    print(f"--- {label}")
    print("  verdict:", r["verdict"], "| reasons:", r["reasons"])
    print("  peaks:", {k: v for k, v in r["peaks"].items() if not k.endswith("_s")})
    print("  max_equilibrium_residual:", r["max_equilibrium_residual"])
    print("  keys mentioning success/moment:", [k for k in r if "success" in k or "moment" in k or "n_m" in k])
    print("  max |efforts| written to bundle:", float(np.abs(out.efforts).max()))

# A: every frame's QP failed. The real allocator then returns the ZERO iterate with
#    success=False (contact_force_allocator.py:768-781) and a large equilibrium residual.
def all_frames_failed(adapter, t, q, v, a, settings):
    n = len(t)
    return SimpleNamespace(time_s=t, tau_actuated=np.zeros((n, 3)), f_ground=np.zeros((n, 3)),
                           lambda_grip=np.zeros((n, 6)), delta_tau_root=np.zeros((n, 6)),
                           max_equilibrium_residual=812.0, success=False,
                           as_dict=lambda: {"success": False})
run("A: all frames failed to solve (zero iterate, success=False, residual 812)", all_frames_failed)

# B: the allocator balances the motion with a 5 kN*m ROOT MOMENT and a 3 kN*m GRIP MOMENT,
#    zero root force / zero grip force.
def huge_moments(adapter, t, q, v, a, settings):
    n = len(t)
    lam = np.zeros((n, 6)); lam[:, 3:] = 3000.0 / np.sqrt(3)
    root = np.zeros((n, 6)); root[:, 3:] = 5000.0 / np.sqrt(3)
    return SimpleNamespace(time_s=t, tau_actuated=np.full((n, 3), 10.0), f_ground=np.zeros((n, 3)),
                           lambda_grip=lam, delta_tau_root=root, max_equilibrium_residual=1e-9,
                           success=True, as_dict=lambda: {"success": True})
run("B: 5000 N*m root residual moment + 3000 N*m grip moment", huge_moments)
```

Output (case A is this finding; case B belongs to UD-G-04):

```text
--- A: all frames failed to solve (zero iterate, success=False, residual 812)
  verdict: plausible | reasons: []
  peaks: {'grip_force_n': 0.0, 'joint_torque_n_m': 0.0, 'joint_torque_coordinate': 'c', 'root_residual_n': 0.0}
  max_equilibrium_residual: 812.0
  keys mentioning success/moment: ['shaft_mismatch_n_m']
  max |efforts| written to bundle: 0.0
--- B: 5000 N*m root residual moment + 3000 N*m grip moment
  verdict: plausible | reasons: []
  peaks: {'grip_force_n': 0.0, 'joint_torque_n_m': 10.0, 'joint_torque_coordinate': 'c', 'root_residual_n': 0.0}
  max_equilibrium_residual: 1e-09
  keys mentioning success/moment: ['shaft_mismatch_n_m']
  max |efforts| written to bundle: 10.0
```

Refutation attempts: searched `kinetic_match.py` for any read of `success` or any comparison on `max_equilibrium_residual` (none); checked whether `main()` or `run_kinetic_match` fail on a bad result (`main` logs the verdict and returns 0, line 786–787); searched `kinetic_hud_provenance.py` for any read of solver success (none).

## Why It Is Wrong

A zero iterate is the absence of a solution, not a solution with small forces. The documentation tells the reader to "render forces only … from a plausible result" and that `max_equilibrium_residual` "should be near zero" (`docs/motion_pipeline/kinetic_match.md:84–87`), so the verdict is the gate downstream consumers are told to trust. `AGENTS.md` makes the kinetic match the required source of forces for a new best match precisely because "a kinematic best match has zero efforts"; this path can hand back zero efforts under a passing verdict.

## Impact

A kinetic match whose solver failed on some or all frames produces a bundle labelled `replay_mode: inverse_dynamics` with a plausible verdict. Failed frames appear as instants of zero torque and zero grip force inside an otherwise smooth series, or as an entirely zero series. Any figure, HUD or comparison built from it presents missing data as a physical result.

## Fix Specification

1. In `kinetic_match.py::_body_view`, carry `success` through: add `success=bool(getattr(result, "success", False))` to the returned namespace. Default to `False`, so a result object without the attribute fails closed.
2. In `multi_engine_torque_allocator.py::allocate_trajectory`, also return the per-frame success flags (for example `frame_success: tuple[bool, ...]` on the trajectory result) so the receipt can say which frames failed. Keep the existing aggregate `success`.
3. In `kinetic_match.py::_receipt`:
   1. Add a reason `"allocation did not solve on N of M frames"` whenever `result.success` is false.
   2. Add a setting `max_equilibrium_residual` to `KineticMatchSettings` and `src/config/kinetic_match.json`, validated finite and positive like the other limits. Take its default from the allocator's own stated bound ("acceleration parity error … < 1e-4", `contact_force_allocator.py:6`). Add a reason when `result.max_equilibrium_residual` exceeds it or is not finite.
   3. Add `"allocation_success"` and `"failed_frames"` (count and first failing time) to the receipt.
4. In `kinetic_match()`, when any frame failed, write NaN, not zero, into the effort rows of the failed frames before interpolation, or refuse to write efforts at all. Check first what `InputBundle` validation accepts; if it rejects non-finite efforts, raise a `ValueError` naming the failed frames instead of returning a bundle.
5. In `main()`, return a non-zero exit status when the verdict is implausible, and document it in `docs/motion_pipeline/kinetic_match.md`.
6. Update `docs/motion_pipeline/kinetic_match.md` ("Reading the Receipt") to list the new fields and to say that `verdict` now covers solver success and equilibrium.
7. Do **not** change the allocator's zero-iterate return, do not raise the equilibrium threshold to make an existing bundle pass, and do not treat a missing `success` attribute as success.

## Tests to Add

- In `tests/unit/motion_matching/test_kinetic_match_15685.py`: with the existing stub adapter, inject an allocation result with `success=False`, zero arrays and `max_equilibrium_residual=812.0`; assert the verdict is `implausible`, that a reason mentions the allocation, and that no all-zero effort table is returned as a valid result.
- Same harness, `success=True` with `max_equilibrium_residual=1.0`: assert `implausible` with an equilibrium reason.
- Same harness, `success=True`, residual `1e-9`, peaks under the limits: assert `plausible` (guards against over-tightening).
- A CLI test that `main()` returns non-zero for an implausible receipt.

## Acceptance Criteria

Implementation note (#17068): step 4 takes its "raise" branch, so case A raises
`AllocationFailedError`. The verdict and both fields below are read from the
`receipt` attribute of that error, and the CLI logs them.

- [ ] `repro_AB_receipt_verdict.py` case A reports `verdict: implausible` with a reason naming the failed allocation.
- [ ] The receipt contains `allocation_success` and `failed_frames`.
- [ ] No code path writes zero efforts for a frame whose allocation failed.
- [ ] `src/config/kinetic_match.json` carries the equilibrium limit and `load_settings` validates it.
- [ ] The existing kinetic-match unit tests still pass without loosening any limit.

## Size and Dependencies

S. No dependencies. UD-G-04 edits the same `_receipt` function; land them together or UD-G-01 first.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
