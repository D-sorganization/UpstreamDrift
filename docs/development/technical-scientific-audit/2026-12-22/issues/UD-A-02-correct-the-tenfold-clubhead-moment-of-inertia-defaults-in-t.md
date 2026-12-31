# UD-A-02: Correct the Tenfold Clubhead Moment-of-Inertia Defaults in the Swing→Flight Pipeline

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-02`                                                                                         |
| Severity                 | High                                                                                              |
| Category                 | units                                                                                             |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Confirmed by independent verifier                                                                 |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Physics                                                                                           |
| Suggested Labels         | `physics`, `needs-triage`                                                                         |
| Size                     | S                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 1                                                                                                 |
| Depends On               | None                                                                                              |
| Related                  | None                                                                                              |
| Shares Files With        | `UD-A-14`                                                                                         |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | none                                                                                              |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

The cited defaults are real. With 110 mph driver strikes and the Rust flight kernel, a 20 mm toe strike loses 0.30 % ball speed at 5e-3 kg·m² and 3.21 % at 4.5e-4, matching the closed form (0.9970 and 0.9679). Carry differs by 9.0 m (214.5 against 205.5 m), more than the 5–7 m estimated.

**Narrower impact:** centred strikes are identical, so the GUI tile, manual provider and swing optimiser, which set no offset, are unaffected. The affected paths are the strokes-gained dispersion builder, whose docstring calls the value a placeholder, and the native-viewer flight tracer. Carry scatter falls by about a quarter (12.5 against 16.5 yd for 12 mm strike scatter), not tenfold.

**Fix is unsafe as written:** `club_impact_settings.json` also holds `reference_head_moi_kg_m2: 0.005`, and the club value recommended for the 7-iron is scaled from it (2.17e-3). Correct that first; otherwise the proposed 1e-3 limit rejects the 7-iron.

## Locations

- `src/shared/python/core/physics_constants.py` (lines 161-163)
- `src/shared/python/impact_parameters/flight_report.py` (lines 116-119)
- `src/shared/python/physics/swing_ball_flight_pipeline.py` (lines 121-124, 123)
- `src/shared/python/physics/swing_state_providers.py` (lines 248)
- `src/shared/python/sg_optimizer/shot_model/physics_simulator.py` (lines 102-109)

## Problem

`SwingState.clubhead_moi` defaults to `5e-3` kg·m² and the optimiser presets use `5e-3` (driver) and `4e-3`
(7-iron). The repository's own constant is `DRIVER_MOI_KG_M2 = 4.5e-4` kg·m², and the equipment-rule ceiling for
a driver head is 5,900 g·cm² = 5.9e-4 kg·m² (iron heads are lower still). The pipeline defaults are therefore 8–11× too large, which makes the
head almost immune to twisting and under-predicts the ball-speed loss of off-centre strikes by about a factor of ten.

## Evidence

`swing_ball_flight_pipeline.py:121-124`:

```python
    clubhead_mass: float = 0.200
    clubhead_loft_deg: float = 10.5
    clubhead_moi: float = 5e-3
    impact_offset: np.ndarray | None = None
```

`swing_optimizer.py:110-111` and `:124-125`:

```python
            clubhead_mass=0.200,
            clubhead_moi=5e-3,
```

```python
            clubhead_mass=0.268,
            clubhead_moi=4e-3,
```

`physics_constants.py:161-163`:

```python
DRIVER_MOI_KG_M2 = PhysicalConstant(
    4.5e-4, "kg·m²", "Typical Driver Specs", "Driver clubhead MOI about CG"
)
```

A production caller that supplies an offset but no MOI, `sg_optimizer/shot_model/physics_simulator.py:102-109`:

```python
    return SwingState(
        clubhead_velocity=direction * speed * MPH_TO_MS,
        clubhead_angular_velocity=np.zeros(3),
        clubhead_orientation=normal,
        clubhead_loft_deg=CLUB_LOFT_DEG[skill],
        impact_offset=np.array([toe, high]) / 1000.0,
        engine_name="sg_optimizer",
    )
```

Reproduction (`../evidence/UD-A/t07_pipeline.py.txt`; 50 m/s head, 10.5° loft, 200 g, e = 0.83, via `ImpactSolverAPI`):

```
DRIVER_MOI_KG_M2 = 0.00045 kg m^2 = 4500.0 g cm^2 ; USGA limit 5900 g cm^2 = 5.9e-4 kg m^2
SwingState default 5e-3    centre 73.206 m/s | 10 mm 73.152 (-0.07%) | 20 mm 72.988 (-0.30%) | 30 mm 72.718 (-0.67%)
DRIVER_MOI_KG_M2 4.5e-4    centre 73.206 m/s | 10 mm 72.604 (-0.82%) | 20 mm 70.855 (-3.21%) | 30 mm 68.121 (-6.95%)
SwingState.clubhead_moi default = 0.005
```

## Why It Is Wrong

The normal effective mass at an offset r is `1 / (1/m + r²/I)` (`impact_model/contact_kinematics.py`,
`normal_effective_inverse_mass`). With m = 0.2 kg, r = 20 mm: I = 4.5e-4 gives 0.1698 kg, I = 5e-3 gives 0.1969 kg
(centre 0.2000 kg). 1 kg·m² = 1e7 g·cm², so 5e-3 kg·m² is 50,000 g·cm² — more than eight times the
limit the R&A/USGA Equipment Rules set for wood-type heads (Part 2, Section 4, clubhead dimensions, volume and
moment of inertia: 5,900 g·cm² plus a 100 g·cm² test tolerance).

## Impact

`sg_optimizer` strike-pattern shot simulation, the manual swing-state provider, the swing→flight GUI tile and
`SwingImpactOptimizer` all run with the inflated value. A 20 mm toe or heel strike loses 0.30 % of ball speed
instead of 3.2 % (of order 5–7 m of driver carry; estimate, not computed), so dispersion and distance penalties for poor strike
quality — the quantity the strokes-gained shot model exists to estimate — are suppressed by an order of magnitude.

## Fix Specification

1. `swing_ball_flight_pipeline.py:123`: change the default to `float(DRIVER_MOI_KG_M2)` (import from
   `src.shared.python.core.physics_constants`).
2. `swing_optimizer.py:111`: use `float(DRIVER_MOI_KG_M2)`. For the 7-iron preset (`:125`) do not invent a number:
   take the head inertia from the same club specification the rest of the repository uses
   (`impact_parameters/flight_report.py:116-119` reads `club.head_moi_kg_m2` from a `ClubSpec`); if no sourced
   7-iron value exists, add a `PhysicalConstant` with a cited source and a provisional flag, and say so in the
   docstring.
3. Add a DbC precondition in `SwingBallFlightPipeline._build_pre_impact_state`: raise `ValueError` unless
   `0 < swing.clubhead_moi <= 1.0e-3` kg·m², with a message stating the unit and the 5.9e-4 rule ceiling
   (1.0e-3 leaves room for high-MOI putters). Do not clamp silently.
4. `swing_state_providers.py:248` passes `float(np.max(kinematics.inertia_diagonal))`; keep it, but it must pass
   the new bound — if the MJCF head inertia exceeds it, fix the model data rather than widening the bound.
5. Regenerate any golden outputs that depended on the old default through their generators (search tests for
   `clubhead_moi` and `SwingState(`); record the numeric change in the PR and add a SPEC change fragment. Do not
   hand-edit golden files and do not relax comparison tolerances.
6. Update the impact section of `manuals/upstreamdrift` with the unit (kg·m²), the default and its source.

## Tests to Add

`tests/unit/physics/test_swing_state_moi_default.py`:

- `test_default_moi_is_physical`: `SwingState(...).clubhead_moi == float(DRIVER_MOI_KG_M2)` and `<= 5.9e-4`.
- `test_offcentre_speed_loss_matches_effective_mass`: 50 m/s, 10.5°, 200 g, e = 0.83, 20 mm horizontal offset →
  ball speed ratio to centred strike = 0.9679 ± 0.0005 (closed form
  `[M_e/(M_e+m_b)] / [M/(M+m_b)]`, `M_e = 1/(1/M + r²/I)` gives 0.9679 for the normal component).
- `test_unphysical_moi_rejected`: `clubhead_moi=5e-3` raises `ValueError`.

## Acceptance Criteria

- [ ] No default or preset clubhead MOI in `src/shared/python/physics/` exceeds 5.9e-4 kg·m² without a cited source.
- [ ] `t07_pipeline.py` shows the same off-centre losses for the `SwingState` default as for `DRIVER_MOI_KG_M2`.
- [ ] Pipeline rejects MOI > 1e-3 kg·m² with a descriptive error.

## Size and Dependencies

S. Independent. Golden-file regeneration may add lines; keep it in the same PR.

## Reproduction Scripts

- [`t07_pipeline.py.txt`](../evidence/UD-A/t07_pipeline.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
