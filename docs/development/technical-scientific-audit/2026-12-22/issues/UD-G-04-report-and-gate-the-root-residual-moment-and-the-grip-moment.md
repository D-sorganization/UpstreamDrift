# UD-G-04: Report and Gate the Root Residual Moment and the Grip Moment

| Field                    | Value                                                                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-04`                                                                                                                                         |
| Severity                 | Medium                                                                                                                                            |
| Category                 | validation-gap                                                                                                                                    |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                                              |
| Independent Verification | Confirmed by independent verifier                                                                                                                 |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals)                              |
| Suggested Issue Template | Bug                                                                                                                                               |
| Suggested Labels         | `bug`, `needs-triage`                                                                                                                             |
| Size                     | M                                                                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                                                                   |
| Wave                     | 2                                                                                                                                                 |
| Depends On               | `UD-G-06`                                                                                                                                         |
| Related                  | `UD-G-01`                                                                                                                                         |
| Shares Files With        | `UD-G-01`, `UD-G-05`, `UD-G-06`, `UD-G-09`, `UD-G-10`                                                                                             |
| Owner Decision Needed    | No                                                                                                                                                |
| Prior Coverage           | None found for the default method. The 2026-12-18 critique's Weakness 2 is the analogous gap in the tracked method (pelvis orientation unscored). |
| Baseline Commit          | `06eb3654b6e3`                                                                                                                                    |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

The receipt uses only the three force components of each wrench, and the module holding the 35 N m ceiling is called only by its unit test. On the committed 1.8 s dynamics record, 3 of 101 allocated frames pass the 50 N force limit while exceeding 35 N m (maximum 40 N m). I also allocated about 20,000 random root accelerations at the address pose. Of the frames under 50 N, 11% exceeded 35 N m, with a maximum of 76 N m. Severity is lowered because the gap is bounded in practice: force and moment slack share one penalty and grew together (frames under 10 N never exceeded 14 N m). The finding's "hundreds of newton-metres" with a residual of "a few newtons" appears only with a stubbed allocator. The fix specification is sound; gate the moment and report the grip moment.

## Locations

- `docs/motion_pipeline/kinetic_match.md` (lines 79-87)
- `src/config/kinetic_match.json`
- `src/shared/python/motion_matching/contact_force_allocator.py` (lines 425)
- `src/shared/python/motion_matching/kinetic_match.py` (lines 319-320, 329, 339-340, 346-349)
- `src/shared/python/motion_matching/kinetic_residual_contract.py` (lines 278-283, 36-40, 36-46)
- `src/shared/python/motion_matching/multi_engine_torque_allocator.py` (lines 83-84)

## Problem

The root residual is the wrench the floating base would need from nowhere for the motion to balance: three force components and three moment components. The grip closure force is likewise a six-component wrench. The receipt takes the norm of the first three columns of each and ignores columns 3 to 5. A motion can need hundreds of newton-metres of unexplained moment at the pelvis and still be reported as plausible with a root residual of a few newtons. A contract module that does define a root-moment ceiling (35 N·m), a friction-cone check and an unloaded-contact check exists in the slice, but nothing calls it.

## Evidence

```python
# kinetic_match.py:319–320
    grip_n = np.linalg.norm(np.asarray(result.lambda_grip)[:, :3], axis=1)
    root_n = np.linalg.norm(np.asarray(result.delta_tau_root)[:, :3], axis=1)
```

Both arrays have six columns (`multi_engine_torque_allocator.py:83–84`: `lambda_grip: Array  # (n_frames, 6)`, `delta_tau_root: Array  # (n_frames, 6)`). The root coordinates of the full-body model are three translations followed by `HipInputX/Y/Z`, so columns 3 to 5 are moments in N·m.

The unused gate (`kinetic_residual_contract.py:36–40`):

```python
CANONICAL_CEILINGS: Mapping[str, float] = MappingProxyType(
    {
        "root_force_limit_n": 50.0,
        "root_moment_limit_nm": 35.0,
```

`grep -rn "kinetic_residual_contract\|evaluate_kinetic_residuals" src scripts tests` returns only the module itself and its own unit test.

Reproduction on the real MuJoCo force adapter and the real allocator, built exactly as `kinetic_match._allocate` builds them, at static leaning poses, scored by the real `_receipt`:

```python
"""UD-G repro B (real adapter): a statically impossible lean is 'plausible'.

Real MuJoCo adapter + real conic allocator + the real kinetic_match._receipt.  The
golfer is held static (v = a = 0) at the committed driver address pose, then rotated
about the pelvis so the centre of mass is far outside the feet.  Pushing-only ground
forces cannot balance that; the allocator closes the balance with a root residual."""
import json, warnings
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from src.shared.python.motion_matching import kinetic_match as km
from src.shared.python.motion_matching.multi_engine_torque_allocator import (
    MujocoForceAdapter, MultiEngineTorqueAllocator)

FIX = Path("<checkouts>/UpstreamDrift/tests/fixtures/club_face")
spec_bytes = (FIX / "spec_driver.json").read_bytes()
pose = json.loads((FIX / "address_poses.json").read_text())["poses"]["driver"]
settings = km.load_settings()
adapter = MujocoForceAdapter(spec_bytes)
native = list(adapter.coordinate_order)
src = list(pose["coordinate_order"])
q_addr = np.array([pose["q_rad"][src.index(n)] for n in native], dtype=float)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    alloc = MultiEngineTorqueAllocator(adapter=adapter, regularisation_grip=settings.regularisation_grip,
                                       root_penalty_weight=settings.root_penalty_weight)
n = 12
t = np.arange(n) * 0.002
zeros = np.zeros((n, adapter.nv))
print("limits: root_residual_limit_n =", settings.root_residual_limit_n,
      "| kinetic_residual_contract root moment ceiling = 35 N m (unwired)")
for coord in ("HipInputX", "HipInputY"):
    for lean in (0.0, 0.5, 1.0):
        q = q_addr.copy(); q[native.index(coord)] += lean
        res = alloc.allocate_trajectory(t, np.tile(q, (n, 1)), zeros, zeros, stride=settings.stride)
        receipt = km._receipt(km._body_view(res, adapter, []), adapter, settings, SimpleNamespace(provenance={}))
        root = np.asarray(res.delta_tau_root)
        print(f"{coord} +{lean:.1f} rad | verdict {receipt['verdict']:11s} | receipt root_residual_n "
              f"{receipt['peaks']['root_residual_n']:8.3f} | actual root FORCE {np.linalg.norm(root[:, :3], axis=1).max():8.3f} N, "
              f"root MOMENT {np.linalg.norm(root[:, 3:], axis=1).max():8.3f} N m | success {res.success} "
              f"| eq res {res.max_equilibrium_residual:.1e}")
```

Output:

```text
limits: root_residual_limit_n = 50.0 | kinetic_residual_contract root moment ceiling = 35 N m (unwired)
HipInputX +0.0 rad | verdict plausible   | receipt root_residual_n    0.003 | actual root FORCE    0.003 N, root MOMENT    0.011 N m | success True | eq res 3.4e-13
HipInputX +0.5 rad | verdict plausible   | receipt root_residual_n    2.497 | actual root FORCE    2.497 N, root MOMENT    2.847 N m | success True | eq res 5.4e-10
HipInputX +1.0 rad | verdict implausible | receipt root_residual_n   66.764 | actual root FORCE   66.764 N, root MOMENT   80.145 N m | success True | eq res 1.5e-09
HipInputY +0.0 rad | verdict plausible   | receipt root_residual_n    0.003 | actual root FORCE    0.003 N, root MOMENT    0.011 N m | success True | eq res 3.4e-13
HipInputY +0.5 rad | verdict plausible   | receipt root_residual_n   44.467 | actual root FORCE   44.467 N, root MOMENT   55.136 N m | success True | eq res 3.3e-10
HipInputY +1.0 rad | verdict implausible | receipt root_residual_n  144.076 | actual root FORCE  144.076 N, root MOMENT  196.202 N m | success True | eq res 2.0e-09
```

At `HipInputY +0.5 rad` the allocation needs a 55.1 N·m root moment, above the unwired 35 N·m ceiling, and the verdict is "plausible" because the force part is 44.5 N, under the 50 N limit. Case B of `../evidence/UD-G/repro_AB_receipt_verdict.py.txt` (output under UD-G-01) shows the general statement: a 5,000 N·m root moment and a 3,000 N·m grip moment give `root_residual_n: 0.0`, `grip_force_n: 0.0`, verdict "plausible".

Refutation attempts: checked whether the allocator constrains the moment slack to zero separately (it does not; all six root slack variables share the penalty `root_penalty`, `contact_force_allocator.py:425`); checked whether `root_residual_window_s` covers moments (it is computed from the same `root_n`).

## Why It Is Wrong

Dynamic consistency of an inverse-dynamics solution is judged on the full residual wrench. A residual moment at the pelvis means the ground reaction's point of application cannot be where the feet are, which is the standard symptom of inconsistent kinematics or wrong segment inertia. Checking only the force lets exactly that failure through. The documented reading of the receipt, "render forces only inside the root-residual window, and only from a plausible result", then authorises rendering it.

## Impact

Joint torques of the trunk and lead leg absorb whatever the root moment slack does not, so an ungated root moment goes with distorted hip and lumbar torques that are published as plausible. The grip moment is the quantity the closed arm–club loop makes non-unique; hiding it hides the main sensitivity of the solution.

## Fix Specification

1. In `kinetic_match.py::_receipt`, compute `root_moment = norm(delta_tau_root[:, 3:6])` and `grip_moment = norm(lambda_grip[:, 3:6])` and add peaks `root_residual_moment_n_m`, `root_residual_moment_time_s`, `grip_moment_n_m`, `grip_moment_time_s`.
2. Add `root_residual_moment_limit_n_m` to `KineticMatchSettings` and `src/config/kinetic_match.json`. Take the default (35.0) from `kinetic_residual_contract.CANONICAL_CEILINGS["root_moment_limit_nm"]`, and extend the existing unit test that pins the contract ceilings against the JSON so the two cannot drift. Add a reason when the peak exceeds it.
3. Make `root_residual_window_s` the span in which both the force and the moment are under their limits.
4. Report the grip moment without gating it until a limit with a stated source exists (see Open Questions). Do not invent a number.
5. Wire the existing contract: after allocation, build a `KineticResidualSeries` from the result (`root_force_residual_n`, `root_moment_residual_nm`, `joint_torques_nm`, `grip_force_n`, `ground_reaction_force_n` from `f_ground`, `contact_admitted` from the contact mask of UD-G-06, `impact_window_mask` from the bundle's impact time) and call `evaluate_kinetic_residuals(series)`. Put its verdict dictionary in the receipt under `residual_contract`, and add a reason when it fails. If a required series cannot be built yet (the contact mask before UD-G-06 lands), record `residual_contract: {"status": "not_evaluated", "reason": ...}`; do not pass placeholder arrays.
6. Update `docs/motion_pipeline/kinetic_match.md` ("Reading the Receipt", "Known Limits") and the kinetic-match chapter of the design manual under `manuals/upstreamdrift`, then run `python3 -m scripts.check_design_manual_governance`.
7. Do **not** raise the 50 N or 35 N·m limits to keep an existing match plausible. If the current best match becomes implausible, that is the finding; record it in the receipt.

## Tests to Add

- Stub-harness test: allocation result with `delta_tau_root[:, 3:6]` of 100 N·m and zero force; assert `implausible` and a reason naming the root moment.
- Stub-harness test: 20 N·m root moment, everything else small; assert `plausible`.
- A real-adapter test, marked `integration` and skipped when MuJoCo is missing: the static lean of `repro_B_real_root_moment.py` at `HipInputY +0.5 rad`; assert the receipt reports a root moment above 35 N·m and is implausible.
- Extend the ceiling-pinning test to the new JSON key.

## Acceptance Criteria

- [ ] `repro_B_real_root_moment.py` prints `implausible` for `HipInputY +0.5 rad` and the receipt carries the moment.
- [ ] The receipt has `root_residual_moment_n_m` and `grip_moment_n_m`.
- [ ] `evaluate_kinetic_residuals` has a production caller, or the receipt states why it was not evaluated.
- [ ] No limit in `src/config/kinetic_match.json` or `CANONICAL_CEILINGS` was widened.

## Size and Dependencies

M. Step 5 depends on UD-G-06 for a real contact mask. Steps 1 to 4 are independent and should land first, with UD-G-01.

## Reproduction Scripts

- [`repro_AB_receipt_verdict.py.txt`](../evidence/UD-G/repro_AB_receipt_verdict.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
