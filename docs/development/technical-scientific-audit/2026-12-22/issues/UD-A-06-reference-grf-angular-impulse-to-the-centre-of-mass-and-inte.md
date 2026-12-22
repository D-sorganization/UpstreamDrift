# UD-A-06: Reference GRF Angular Impulse to the Centre of Mass and Integrate the Free Moment

| Field                    | Value                                                                                             |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-A-06`                                                                                         |
| Severity                 | Medium                                                                                            |
| Category                 | scientific-accuracy                                                                               |
| Auditor Confidence       | Confirmed-Reproduced                                                                              |
| Independent Verification | Not independently re-verified                                                                     |
| Domain                   | [UD-A](../domains/UD-A.md) — Shared Physics Core: Ball Flight, Aerodynamics, Impact, Contact, GRF |
| Suggested Issue Template | Physics                                                                                           |
| Suggested Labels         | `physics`, `needs-triage`                                                                         |
| Size                     | S                                                                                                 |
| Suggested Assignee       | Low-level agent                                                                                   |
| Wave                     | 2                                                                                                 |
| Depends On               | None                                                                                              |
| Related                  | None                                                                                              |
| Shares Files With        | `UD-A-13`, `UD-N-04`, `UD-R-13`                                                                   |
| Owner Decision Needed    | No                                                                                                |
| Prior Coverage           | overlaps F-UD-019 (still present)                                                                 |
| Baseline Commit          | `06eb3654b6e3`                                                                                    |

## Locations

- `manuals/upstreamdrift/calculation-registry.json`
- `src/shared/python/dashboard/_recorder_analysis.py` (lines 136-142)
- `src/shared/python/physics/ground_reaction_forces.py` (lines 195-261, 400-402)

## Problem

`GRFAnalyzer.compute_impulse_metrics` integrates r × F about the laboratory origin, so
`ImpulseMetrics.angular_impulse` changes when the force plate is moved. `compute_angular_impulse` never adds the
plate's free moment (`GRFTimeSeries.moments` is stored and unused). `analyze()` silently substitutes the first COM
sample when the COM trajectory length differs from the force series, and returns zeros when no COM was supplied.
`validate_grf_cross_engine` compares the origin-referenced quantity.

## Evidence

`ground_reaction_forces.py:400-402`:

```python
        # Angular impulse (about origin if no COM specified)
        ref_point = np.zeros(3)
        angular_impulse = compute_angular_impulse(forces, cops, timestamps, ref_point)
```

`:246-249`:

```python
        r = cops - reference_point

        # Compute torque (moment) at each time step
        torques = np.cross(r, forces)
```

`:456-460`:

```python
            ref_golfer = (
                self.golfer_com_trajectory
                if len(self.golfer_com_trajectory) == len(timestamps)
                else self.golfer_com_trajectory[0]
            )
```

Reproduction (`../evidence/UD-A/t09_misc.py.txt`, section A; 0.3 s synthetic stance, free moment Tz = 15·sin(12 t) N·m):

```
  ImpulseMetrics.angular_impulse lab origin      : [ 58.58  -32.237  -0.379]
  same swing, plate+COM shifted 1 m in x          : [  58.58  -331.936   -2.985]
  about-COM impulse (invariant, as it should be)  : [-18.952  -1.519  -0.058] [-18.952  -1.519  -0.058]
  about-COM impulse with free moment zeroed       : [-18.952  -1.519  -0.058]   (integral of supplied Tz = 2.371 N m s is never added)
  COM sampled at half rate (151 vs 301 rows)      : [-18.952  -2.426  -0.078]   <- silently uses com[0] only
```

## Why It Is Wrong

The angular impulse the ground delivers to the body about its centre of mass is
`∫ [(r_COP − r_COM) × F + T_free ẑ] dt`. The lab-origin value is not a property of the movement (it changed from
−32 to −332 N·m·s under a 1 m shift). The vertical component here is −0.058 N·m·s from r × F while the free
moment contributes +2.371 N·m·s — the dominant term for rotation about the vertical axis is the one omitted.

## Impact

`src/shared/python/dashboard/_recorder_analysis.py:144` builds a `GRFAnalyzer` for the dashboard. Reported angular
impulse magnitudes depend on plate placement; vertical angular impulse (the rotational drive in a golf swing) is
missing the free-moment term; mismatched COM sampling yields a plausible but wrong number with no warning.

## Fix Specification

1. `compute_angular_impulse(forces, cops, timestamps, reference_point, free_moments=None)`: add the optional
   `(N, 3)` argument, validate its shape, and integrate `np.cross(r, forces) + free_moments`.
2. `compute_impulse_metrics`: add a required-by-default reference — use `self.golfer_com_trajectory` when set
   (windowed with the same mask), otherwise raise `ValueError("set_com_trajectories() must be called before
computing angular impulse")`. Add an explicit opt-in `reference="lab_origin"` keyword for callers that really
   want the origin, and record the choice in a new `ImpulseMetrics.reference` string field.
3. `analyze()`: raise `ValueError` when a COM trajectory length differs from `len(timestamps)` (state both
   lengths); remove the `[0]` fallback. When no COM is set, return `None` for the two about-COM fields (change the
   `GRFSummary` annotations to `np.ndarray | None`) instead of zeros.
4. Pass `data.moments` as `free_moments` in both methods. Document in `GRFTimeSeries` that `moments` is the free
   moment about the COP (only the vertical component is physically non-zero for a flat plate); if a caller stores
   the moment about the plate origin instead, it must convert first — add that sentence, do not guess.
5. `validate_grf_cross_engine`: compare about-COM impulse when both series carry a COM, otherwise compare about the
   first sample's COP and label the result; replace the per-component relative test with
   `norm(a − b) <= tol · max(norm(a), norm(b), 1e-9)`.
6. Update `_recorder_analysis.py` for the new signatures. Do not keep the old behaviour behind a default.

## Tests to Add

`tests/unit/physics/test_grf_angular_impulse_reference.py`:

- `test_about_com_impulse_is_translation_invariant`: shift `cops` and COM by (1, 0, 0) → equal to 1e-9.
- `test_free_moment_is_integrated`: zero forces, `moments[:, 2] = 15·sin(12 t)` on t ∈ [0, 0.3] →
  vertical impulse = 15·(1 − cos 3.6)/12 = 2.3710 N·m·s within 1e-3 (trapezoid, 301 samples).
- `test_com_length_mismatch_raises`; `test_missing_com_raises_in_impulse_metrics`.
- `test_lab_origin_is_opt_in_and_labelled`.

## Acceptance Criteria

- [ ] `t09_misc.py` section A: shifted and unshifted `ImpulseMetrics.angular_impulse` agree; the free-moment
      integral appears in the vertical component.
- [ ] No code path silently substitutes a single COM sample or zeros.

## Size and Dependencies

S–M. Independent.

## Merged Report UD-R-05: Make GRF Angular Impulse Reference-Explicit, Include the Free Moment, and Reject Mismatched COM Trajectories

A second auditor reported the same defect from a different angle. Fix both together; where the two
specifications differ, the one above governs unless a verification note says otherwise.

### Problem (UD-R-05)

Three defects in one quantity:

1. `compute_impulse_metrics` integrates the moment of the GRF about the **laboratory origin**
   (`ref_point = np.zeros(3)`), so `ImpulseMetrics.angular_impulse` changes when the force plate is placed
   somewhere else in the lab.
2. `compute_angular_impulse` integrates only `(cop − ref) × F`. The plate's free moment (`GRFTimeSeries.moments`,
   the vertical torque the foot applies through friction) is stored but never read, so the vertical component —
   the one that matters for golf-swing rotation — omits it.
3. `analyze()` silently replaces a COM trajectory whose length differs from the GRF series with its **first
   sample**.

### Evidence (UD-R-05)

`ground_reaction_forces.py:400-402` and `:455-460`:

```python
        # Angular impulse (about origin if no COM specified)
        ref_point = np.zeros(3)
        angular_impulse = compute_angular_impulse(forces, cops, timestamps, ref_point)
```

```python
        if self.golfer_com_trajectory is not None:
            ref_golfer = (
                self.golfer_com_trajectory
                if len(self.golfer_com_trajectory) == len(timestamps)
                else self.golfer_com_trajectory[0]
            )
```

`:246-249` (the whole torque model):

```python
    r = cops - reference_point

    # Compute torque (moment) at each time step
    torques = np.cross(r, forces)
```

Reproduction (`../evidence/UD-R/repro_f019.py.txt`; `F = (50 sin 2πt, 30 cos 2πt, 800)` N,
`cop = (0.10 + 0.02t, 0.05, 0)` m, COM `(0.1, 0, 1.0)` m, 1 s at 1 kHz):

```
ImpulseMetrics.angular_impulse, lab origin        : [ 40. -88.  -0.]
ImpulseMetrics.angular_impulse, plate moved +1 m x : [  40. -888.    0.]  <- not frame-invariant
about golfer COM (both translated)                 : [40. -8.  0.] [40. -8. -0.]
with 12 N m free moment for 1 s: about-COM impulse  : [40. -8.  0.]  (expected z to grow by 12.0; actual delta z = 0.000)
COM length mismatch (500 vs 1001): analyze() -> [40. -8.  0.] | correct (resampled COM) -> [ 40. 112.   0.]
```

Closed form for the COM-referenced case: `∫[(cop − com) × F] dt = (40, −8, 0)` N·m·s (x: `0.05·800 + ∫30 cos = 40`;
y: `−∫50 sin − ∫0.02t·800 = −8`; z: 0), matching the code when the reference _is_ supplied correctly.

### Fix Specification (UD-R-05)

File: `src/shared/python/physics/ground_reaction_forces.py`.

1. `compute_angular_impulse(forces, cops, timestamps, reference_point, free_moments=None)`: after
   `torques = np.cross(r, forces)` add `if free_moments is not None: torques = torques + free_moments`
   (validate shape `(N, 3)` with `require`). Update the docstring formula to
   `L = ∫ [(r_cop − r_ref) × F + T_free] dt`. Replace the per-component loop with
   `np.trapezoid(torques, timestamps, axis=0)` (keep the `trapz` fallback).
2. Define the meaning of `GRFTimeSeries.moments` in its docstring: "free moment about the COP, lab-frame
   components [N·m]; for a standard plate only the vertical component is non-zero". Add a field
   `moment_reference: Literal["cop", "plate_origin"] = "cop"`. When it is `"plate_origin"`, convert before use:
   `T_free = M_origin − cop × F`. Check what the dashboard recorder stores in `ground_moments`
   (`src/shared/python/dashboard/`, search for `"ground_moments"`) and set the field accordingly at
   `_recorder_analysis.py:136-142`.
3. `compute_impulse_metrics`: pass `free_moments=grf.moments`; add `angular_impulse_reference: str` to
   `ImpulseMetrics` and set it to `"lab_origin"`. Add a keyword `reference_point: np.ndarray | None = None`;
   when given, use it and label `"explicit"`. Update the comment at `:400`.
4. `analyze()` (`:455-476`): when the COM trajectory length differs from `len(timestamps)`, raise
   `ValueError("COM trajectory has N samples but GRF has M; resample before calling analyze()")`. Extend
   `set_com_trajectories` with optional `com_timestamps`; when provided, resample each COM component onto the
   GRF timestamps with `np.interp` inside `set_com_trajectories` (require strictly increasing timestamps and
   that the GRF time span lies inside the COM time span). Pass `free_moments` in both COM-referenced calls.
5. Update the design-manual entry `UP-CALC-ground-reaction-breakdown`
   (`manuals/upstreamdrift/calculation-registry.json`) chapter text with the formula and the reference
   convention, and add a change fragment.

### Tests to Add (UD-R-05)

`tests/unit/physics/test_grf_angular_impulse_reference.py`, using the signals above:

- `test_com_referenced_impulse_closed_form` — equals `(40, −8, 0)`, `abs=1e-3`.
- `test_com_referenced_impulse_is_translation_invariant` — shift `cop` and COM by `(1, 0, 0)`; result unchanged, `abs=1e-9`.
- `test_free_moment_adds_to_vertical_impulse` — `moments[:, 2] = 12.0` → z component increases by `12.0`, `abs=1e-9`.
- `test_plate_origin_moment_reference_converted` — supply `M_origin = cop × F + (0,0,12)` with
  `moment_reference="plate_origin"`; same result as the previous test.
- `test_com_length_mismatch_raises` — 500-sample COM vs 1001-sample GRF, no timestamps → `ValueError`.
- `test_com_resampled_when_timestamps_given` — the moving COM from the repro with `com_timestamps` → `(40, 112, 0)`, `abs=1e-2`.
- `test_impulse_metrics_labels_reference` — `angular_impulse_reference == "lab_origin"` by default.

### Acceptance Criteria (UD-R-05)

- [ ] `repro_f019.py` shows Δz = 12.000 with the free moment and no silent collapse for the mismatched COM.
- [ ] All seven tests pass.
- [ ] The dashboard path sets `moment_reference` explicitly.

## Reproduction Scripts

- [`t09_misc.py.txt`](../evidence/UD-A/t09_misc.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
