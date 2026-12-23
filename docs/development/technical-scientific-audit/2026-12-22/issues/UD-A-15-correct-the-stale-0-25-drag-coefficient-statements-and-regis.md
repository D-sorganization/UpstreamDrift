# UD-A-15: Correct the Stale "0.25" Drag-Coefficient Statements and Registry Entry

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-15`                                                                                         |
| Severity                 | Low                                                                                               |
| Category                 | docs-vs-code                                                                                      |
| Auditor Confidence       | Confirmed-By-Reading                                                                              |
| Independent Verification | Not independently re-verified                                                                     |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Bug                                                                                               |
| Suggested Labels         | `bug`, `needs-triage`                                                                             |
| Size                     | S                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 3                                                                                                 |
| Depends On               | None                                                                                              |
| Related                  | None                                                                                              |
| Shares Files With        | `UD-A-10`, `UD-R-24`                                                                              |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | related to F-UD-026 (dead coefficients)                                                           |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Locations

- `src/shared/python/physics/atmosphere.py` (lines 273-275, 287-289, 331)
- `src/shared/python/physics/ball_properties.py` (lines 41-43)
- `src/shared/python/physics/ball_simulator.py` (lines 182)
- `src/shared/python/physics/physics_parameters.py` (lines 150-151)

## Problem

Three places say the trajectory integrators scale the drag law with `GOLF_BALL_DRAG_COEFFICIENT` (0.25), and the
physics-parameter registry exposes that 0.25 as the editable "Golf ball drag coefficient". The integrators use
`GOLF_BALL_POST_CRISIS_DRAG_COEFFICIENT` (0.187) as the post-crisis floor
(`aerodynamics/_models.py:28`, `aerodynamics/_config.py:57`, `ball_simulator.py:182`). The `cd_dimpled_sphere`
docstring also gives the default as 0.21 with a "registry default" that no longer exists.

## Evidence

`atmosphere.py:287-289`:

```python
        Post-crisis floor Cd. Defaults to 0.21 (zero-spin polynomial baseline);
        ``DragModel`` and ``BallFlightSimulator`` pass ``GOLF_BALL_DRAG_COEFFICIENT``
        (0.25). Positive values are clamped into ``[0.18, 0.30]``, and 0 disables drag.
```

`ball_properties.py:41-43`:

```python
    only; :meth:`calculate_cl` uses the bounded Penner power law. Trajectory
    integrators scale ``cd_dimpled_sphere`` with ``GOLF_BALL_DRAG_COEFFICIENT``
    (0.25) rather than calling :meth:`calculate_cd`.
```

`physics_parameters.py:150-151`: `name="DRAG_COEFFICIENT", value=constants.GOLF_BALL_DRAG_COEFFICIENT,`.
`ball_simulator.py:182`: `drag_coefficient=float(GOLF_BALL_POST_CRISIS_DRAG_COEFFICIENT),`.

## Why It Is Wrong

The floor the code integrates is 0.187 (fitted to the Choi et al. dimpled-sphere data in
`tests/unit/physics/wind_tunnel_drag_15443.json`). A reader who "restores" the documented 0.25 changes the driver
carry from 229.6 m to 201.8 m (−12 %, measured in `t02_enh_consistency.py`).

## Impact

Misleading documentation and a registry parameter that does not describe (or control) the flight model.

## Fix Specification

1. Rewrite the two docstrings to name `GOLF_BALL_POST_CRISIS_DRAG_COEFFICIENT` (0.187) as what the simulators
   pass, and state that the function default (0.21) is a legacy value kept for signature compatibility; do not
   change the default value in this PR (it would alter callers that rely on it).
2. In `physics_parameters.py`, register the post-crisis floor (`POST_CRISIS_DRAG_COEFFICIENT`, 0.187, bounds
   0.18–0.30 to match the clamp in `atmosphere.py:331`) and mark the 0.25 entry as "reference value at Re 1.5e5
   (Bearman & Harvey 1976); not used by the flight kernel", `is_constant=True`.
3. Update the corresponding parameter table in `manuals/upstreamdrift` and run
   `python3 -m scripts.check_design_manual_governance`.

## Tests to Add

`tests/unit/physics/test_aero_coefficient_authority.py`: `test_registry_drag_floor_matches_kernel` — the registry
value named as the flight-kernel floor equals `float(GOLF_BALL_POST_CRISIS_DRAG_COEFFICIENT)` and equals
`AerodynamicsConfig().drag_coefficient`.

## Acceptance Criteria

- [ ] No docstring in `src/shared/python/physics/` states that the integrators use 0.25.
- [ ] The registry distinguishes the kernel floor from the literature reference value.

## Size and Dependencies

S. Independent.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
