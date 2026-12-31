# UD-A-14: Remove or Honour `SwingState.clubhead_loft_deg` and Fix the Pipeline Docstring Example

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-14`                                                                                         |
| Severity                 | Low                                                                                               |
| Category                 | docs-vs-code                                                                                      |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Not independently re-verified                                                                     |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Bug                                                                                               |
| Suggested Labels         | `bug`, `needs-triage`                                                                             |
| Size                     | S                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 3                                                                                                 |
| Depends On               | None                                                                                              |
| Related                  | `UD-A-02`                                                                                         |
| Shares Files With        | `UD-A-02`                                                                                         |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | none                                                                                              |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Locations

- `src/shared/python/impact_parameters/flight_report.py`
- `src/shared/python/physics/swing_ball_flight_pipeline.py` (lines 111, 285-290)
- `src/shared/python/physics/swing_state_providers.py`

## Problem

`SwingState.clubhead_loft_deg` is documented as "Clubface loft angle" and forwarded to
`PreImpactState.clubhead_loft`, but no impact model reads it: launch is determined solely by
`clubhead_orientation` (the face normal). The class docstring example passes a face normal pointing straight up
(`[0, 0, 1]`) with a horizontal head velocity, which gives zero approach speed and raises.

## Evidence

`swing_ball_flight_pipeline.py:285-290`:

```python
        swing = SwingState(
            clubhead_velocity=np.array([45.0, 0.0, 0.0]),
            clubhead_angular_velocity=np.zeros(3),
            clubhead_orientation=np.array([0.0, 0.0, 1.0]),
        )
        result = pipeline.run(swing)
```

Reproduction (`../evidence/UD-A/t07_pipeline.py.txt`):

```
class docstring example -> PreconditionError [DbC pre-condition] launch speed must be > 0 — check clubhead velocity (got: 0.0)
clubhead_loft_deg 10.5 vs 45 with same face normal -> [(65.88555175916751, 8.587547882862475, 2460.34620290135), (65.88555175916751, 8.587547882862475, 2460.34620290135)]
```

(tuples are launch speed m/s, launch angle deg, spin rpm).

## Why It Is Wrong

A parameter named loft that does not change launch angle invites callers to set loft and leave the default
orientation; `swing_state_providers.py:189-198` and `sg_optimizer` happen to set both consistently, but nothing
enforces it, and the documented example cannot run.

## Impact

Low: a caller changing only `clubhead_loft_deg` gets an unchanged shot with no warning.

## Fix Specification

1. In `_build_pre_impact_state`, assert consistency: compute `loft_from_normal = degrees(asin(n_z/|n|))` and raise
   `ValueError` if `abs(loft_from_normal − swing.clubhead_loft_deg) > 0.5` **when the caller set
   `clubhead_loft_deg` explicitly**; implement by changing the field default to `None` and, when `None`, filling
   it from the normal. (For a face rotated open/closed about the vertical the elevation of the normal is still the
   dynamic loft relative to horizontal.)
2. Fix the docstring example to a 10.5° face:
   `clubhead_orientation=np.array([math.cos(math.radians(10.5)), 0.0, math.sin(math.radians(10.5))])`.
3. Update the `SwingState` attribute docs: orientation is authoritative; loft is derived/validated metadata.
4. Callers that pass both (`swing_state_providers.py`, `sg_optimizer`, `impact_parameters/flight_report.py`) need
   no change if they are consistent; the MuJoCo provider passes a user loft with an MJCF face normal
   (`metadata["loft_source"] = "user config (MJCF clubface encodes no loft)"`) — give that provider an explicit
   opt-out flag rather than weakening the check globally.

## Tests to Add

`tests/unit/physics/test_swing_ball_flight_pipeline_5337.py`:

- `test_docstring_example_runs`: the corrected example returns `carry_m > 100` (inject a stub flight simulator if
  the Rust wheel is absent).
- `test_inconsistent_loft_and_normal_rejected`: normal at 10.5°, `clubhead_loft_deg=45` → `ValueError`.
- `test_loft_defaults_from_normal`: omit loft → `PreImpactState.clubhead_loft` = 10.5° ± 1e-9.

## Acceptance Criteria

- [ ] The class docstring example executes.
- [ ] A loft that disagrees with the face normal cannot be passed silently.

## Size and Dependencies

S. Same file as UD-A-02; do both in one PR.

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
