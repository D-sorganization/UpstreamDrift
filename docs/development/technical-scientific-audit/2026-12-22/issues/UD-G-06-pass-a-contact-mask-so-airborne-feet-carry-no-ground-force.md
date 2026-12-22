# UD-G-06: Pass a Contact Mask so Airborne Feet Carry No Ground Force

| Field                    | Value                                                                                                                |
| ------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-G-06`                                                                                                            |
| Severity                 | High                                                                                                                 |
| Category                 | scientific-accuracy                                                                                                  |
| Auditor Confidence       | Confirmed-Reproduced                                                                                                 |
| Independent Verification | Confirmed by independent verifier                                                                                    |
| Domain                   | [UD-G](../domains/UD-G.md) — Motion Matching Core (Kinematic/Kinetic Match, Cost, Inverse Dynamics, Counterfactuals) |
| Suggested Issue Template | Physics                                                                                                              |
| Suggested Labels         | `physics`, `needs-triage`                                                                                            |
| Size                     | M                                                                                                                    |
| Suggested Assignee       | Low-level agent                                                                                                      |
| Wave                     | 1                                                                                                                    |
| Depends On               | None                                                                                                                 |
| Related                  | `UD-G-04`                                                                                                            |
| Shares Files With        | `UD-G-01`, `UD-G-04`, `UD-G-05`, `UD-G-09`                                                                           |
| Owner Decision Needed    | No                                                                                                                   |
| Prior Coverage           | None found. The 2026-12-18 critique discusses the ground-reaction chapter of the manual, not this code path.         |
| Baseline Commit          | `06eb3654b6e3`                                                                                                       |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

No caller on the kinetic-match path supplies a contact mask, and a missing mask means every sphere is active. I measured the effect on a real swing rather than a lifted pose. In the allocation of the committed 1.8 s dynamics record, 21 of 101 frames put more than 20 N on a foot sphere at least 20 mm above the ground, peaking at 2,038 N at 1.566 s. Re-solving sampled frames with a clearance mask changed individual joint torques by up to 167 N m. The effect is confined to late downswing and follow-through: up to 1.278 s no sphere more than 20 mm up carried load, so address and backswing are unaffected. The masked root residual moved only modestly in force (130 to 153 N at 1.296 s) but reached 161 N m from 5.5 N m at 1.404 s, which UD-G-04's missing moment gate would hide.

## Locations

- `src/config/kinetic_match.json`
- `src/shared/python/motion_matching/contact_force_allocator.py` (lines 11, 394-399)
- `src/shared/python/motion_matching/multi_engine_torque_allocator.py` (lines 787-796)

## Problem

The allocator can zero the force on contact spheres that are not touching the ground, and its module docstring lists that as a guaranteed property. The property depends on the caller supplying a contact mask. The only caller in the kinetic-match path never supplies one, and a missing mask means "all spheres in contact". The allocation therefore gives ground reaction to any sphere at any height.

## Evidence

```python
# contact_force_allocator.py:11
4. Contact separation: separated or airborne contact spheres exert strictly zero force.
```

```python
# contact_force_allocator.py:398–399
    if contact_mask is None:
        return np.ones(allocator.n_contact_spheres, dtype=bool)
```

```python
# multi_engine_torque_allocator.py:787–796
        return allocate_contact_frame(
            self.allocator,
            FrameInputs(
                tau_rnea=tau_rnea,
                j_ground=j_ground,
                j_grip=j_grip,
                objective=objective,
                trail_arm_indices=trail_arm_indices,
            ),
        )
```

Reproduction on the real MuJoCo force adapter and allocator, static frame at the committed driver address pose, with the whole body translated upward:

```python
"""UD-G repro C: the kinetic-match allocator gives ground force to airborne spheres.

Real MuJoCo force adapter + real conic allocator, exactly as kinetic_match._allocate
builds them, on a static frame (v = a = 0) of the committed driver spec.  The whole
golfer is then lifted so every contact sphere is far above the ground plane."""
import json, warnings
from pathlib import Path
import numpy as np
from src.shared.python.motion_matching import kinetic_match as km
from src.shared.python.motion_matching.multi_engine_torque_allocator import (
    MujocoForceAdapter, MultiEngineTorqueAllocator)

FIX = Path("<checkouts>/UpstreamDrift/tests/fixtures/club_face")
spec_bytes = (FIX / "spec_driver.json").read_bytes()
spec = json.loads(spec_bytes)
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
mj, model, data = adapter._model._mj, adapter._model.model, adapter._model.data
ground_h = float(spec["contact"]["ground"]["height_m"])
weight = float(np.sum(model.body_mass)) * float(np.linalg.norm(model.opt.gravity))
zero = np.zeros(adapter.nv)

def sphere_clearances(q):
    adapter.compute_contact_jacobian(q)          # sets the MuJoCo state to q
    out = []
    for info in adapter._model._spheres.values():
        out.append(float(data.site_xpos[info["site_id"]][2] - info["radius"] - ground_h))
    return np.array(out)

# which root slide coordinate moves the body vertically?
base = sphere_clearances(q_addr)
lift_idx = max(range(3), key=lambda i: abs((sphere_clearances(q_addr + 0.1 * np.eye(adapter.nv)[i]) - base).mean()))
sign = np.sign((sphere_clearances(q_addr + 0.1 * np.eye(adapter.nv)[lift_idx]) - base).mean())
print("body weight (N):", round(weight, 1), "| vertical root coordinate:", native[lift_idx])
for lift in (0.0, 0.5, 5.0):
    q = q_addr.copy(); q[lift_idx] += sign * lift
    clr = sphere_clearances(q)
    r = alloc.allocate_frame(q=q, v=zero, a=zero)
    fz = np.asarray(r.f_ground).reshape(-1, 3)[:, 2]
    print(f"lift {lift:4.1f} m | min sphere clearance {clr.min():7.3f} m | sum Fz ground {fz.sum():8.1f} N "
          f"({fz.sum() / weight:5.2f} BW) | root residual force {np.linalg.norm(r.delta_tau_root[:3]):.2e} N "
          f"| success {r.success}")
```

Output:

```text
body weight (N): 778.2 | vertical root coordinate: TranslationInputZ
lift  0.0 m | min sphere clearance  -0.003 m | sum Fz ground    778.2 N ( 1.00 BW) | root residual force 3.41e-03 N | success True
lift  0.5 m | min sphere clearance   0.497 m | sum Fz ground    778.2 N ( 1.00 BW) | root residual force 3.41e-03 N | success True
lift  5.0 m | min sphere clearance   4.997 m | sum Fz ground    778.2 N ( 1.00 BW) | root residual force 3.41e-03 N | success True
```

With every contact sphere 5 m above the ground the allocator still returns one body weight of vertical ground force, a root residual of 0.003 N and `success True`.

Refutation attempts: checked whether the adapter's `compute_contact_jacobian` zeroes the rows of separated spheres (it does not; the Jacobian is non-zero at 5 m and the force is allocated); searched for any other construction of `FrameInputs` with a `contact_mask` in `src/` (none on the kinetic-match path).

## Why It Is Wrong

Ground contact is unilateral and local: a foot off the ground transmits no force. In a golf swing the lead heel lifts in the backswing and the trail heel lifts through impact and follow-through, so the support set changes during exactly the motion being analysed. The documentation itself names heel lift as the trigger of the largest allocation artefact it records: with the weld gap open the allocation "reported 5 to 14 kN at the grip and 1 to 4 kN m at the lead shoulder from heel lift" (`docs/motion_pipeline/kinetic_match.md:100–102`).

## Impact

The split of ground reaction between the feet, the centre of pressure and every leg joint torque are wrong whenever a contact sphere is off the ground. Worse for the verdict, the root residual, which is supposed to report "where the motion cannot be balanced", is suppressed: an impossible support is always available, so a motion that needs force from a lifted heel balances with zero residual.

## Fix Specification

1. Add a public method to the force adapters used by the kinetic match (MuJoCo and Pinocchio `force_adapter.py`): `compute_contact_clearance(q) -> ndarray` of shape `(n_contact_spheres,)`, the signed distance in metres from each sphere's surface to the ground plane (negative when penetrating), in the same sphere order as `compute_contact_jacobian`. The reproduction script computes this from the adapter's private sphere table; move that computation behind the public method.
2. Add `contact_activation_distance_m` to `KineticMatchSettings` and `src/config/kinetic_match.json` with a documented basis (marker and fit noise in foot height; see Open Questions for the value). Validate it finite and non-negative.
3. In `MultiEngineTorqueAllocator.allocate_frame`, accept an optional `contact_mask` and forward it in `FrameInputs`. In `allocate_trajectory`, compute `mask = clearance <= contact_activation_distance_m` per frame when the adapter has `compute_contact_clearance`, and pass it.
4. If the adapter does not implement the method, do not default silently: record `contact_mask: "all_active: adapter reports no clearance"` in the trajectory result and surface it in the kinetic-match receipt as a reason for an `implausible` verdict, or as a prominent `contact_model` field if the owner prefers report-only.
5. Add `contact_active_fraction` per sphere and `airborne_frames` (all spheres inactive) to the receipt. With all spheres inactive the allocator has only the root slack; the root residual then reports the missing support, which is the intended behaviour.
6. Correct the docstring at `contact_force_allocator.py:11` to say the property holds for spheres masked out by the caller.
7. Do **not** implement the mask as a soft penalty on force versus height, and do not infer contact from the allocated force.

## Tests to Add

- Real-adapter test (marked `integration`, skipped without MuJoCo): static address pose lifted 0.5 m through `allocate_trajectory`; assert the summed ground force is zero and the root residual force equals body weight within 1%.
- Real-adapter test at the unlifted address pose: assert summed vertical ground force equals body weight within 1% and the root residual is under 1 N (regression guard).
- Unit test of the mask plumbing with a stub adapter whose clearance marks half the spheres airborne: assert zero force on those spheres.

## Acceptance Criteria

- [ ] `repro_C_airborne_contact.py`, run through `allocate_trajectory`, prints zero ground force at 0.5 m and 5 m lift.
- [ ] The receipt reports the contact state used.
- [ ] No kinetic-match path calls the allocator with an implicit all-active mask without saying so in the receipt.

## Size and Dependencies

M. Touches both engine force adapters (outside this slice; coordinate with the engines owner). UD-G-04 step 5 depends on it.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
