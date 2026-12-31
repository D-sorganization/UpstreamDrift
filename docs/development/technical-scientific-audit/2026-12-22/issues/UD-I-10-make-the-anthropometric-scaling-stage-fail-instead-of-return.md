# UD-I-10: Make the Anthropometric Scaling Stage Fail Instead of Returning Scale 1.0

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-10`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | scientific-accuracy                                                                                           |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Confirmed by independent verifier                                                                             |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Physics                                                                                                       |
| Suggested Labels         | `physics`, `needs-triage`                                                                                     |
| Size                     | M                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | None                                                                                                          |
| Shares Files With        | None                                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Recomputed for statures 1.55, 1.75 and 2.00 m. Default arguments always give scale 1.0. The shank pair gives the correct 0.886, 1.000 and 1.143; the upper-arm pair gives 1.098, 1.240 and 1.417, 24% high; adding a pair with missing markers pulls 0.886 to 0.943. **Corrections:** the stage metadata does report `scale_factor: 1.0`, so the result is visible, though not flagged as unscaled. **Severity lowered to Medium:** none of the source files I ran through the pipeline completed scaling (marker files stop earlier with "No skeleton provided"), so it was reached only when a skeleton was attached in code, as the tests do. **Fix note:** the orchestrator always runs scaling and has no switch to skip it. Raising when no pairs are given would make every default run fail, so an explicit skip option must be added in the same change.

## Locations

- `src/shared/python/motion_pipeline/scaling/anthropometric.py` (lines 116-131, 207-208)

## Problem

`scale_skeleton` is the pipeline's subject-scaling stage. As written:

1. With default arguments (`segment_pairs=None`, which is how the orchestrator calls it unless the user
   supplies pairs) the pair list is empty and the global scale is 1.0. The docstring says "If None, uses
   default pairs". The stage reports success.
2. Reference lengths ignore the skeleton passed in: they are fixed fractions of a 1.75 m stature.
3. The segment for a marker pair is looked up from the **proximal marker name** in a small table with
   inconsistent entries (`"lkne": "left_thigh"` but `"rkne": "right_shank"`). Any proximal marker not in the
   table (for example `RSHO`) gets the fallback proportion 0.15, producing a 24 % scale error.
4. A pair whose markers are missing gets scale 1.0 and is averaged in, pulling the result toward 1.
5. The proportions are labelled "de Leva 1996", but 0.245 / 0.246 / 0.186 coincide with the Drillis and
   Contini segment-length fractions reproduced in Winter's textbook. De Leva (1996) defines segments between
   joint centres and is primarily a table of mass and inertia parameters; the attribution should be checked
   against both sources and corrected.
6. `estimate_subject_height` takes `.z` as vertical regardless of the declared up axis and adds 10 cm after
   dividing by 0.82 even when a head-top marker was used.

## Evidence

`anthropometric.py:207-208`:

```python
    if segment_pairs is None:
        segment_pairs = []
```

`:162-163`:

```python
        segment = segment_mapping.get(proximal.lower(), proximal.lower())
        proportion = SEGMENT_PROPORTIONS.get(segment, 0.15)
```

`:238-241`:

```python
        if measured > 0 and ref_length > 0:
            scale_factors[pair_name] = measured / ref_length
        else:
            scale_factors[pair_name] = 1.0
```

Reproduction `../evidence/UD-I/r12_scaling.py.txt` (marker sets generated for three statures with exact proportional
segment lengths). Actual output:

```
stature 1.55 m (expected scale 0.886): default-args scale=1.000; shank pair=0.887; upper-arm pair=1.098; shank + one missing pair=0.943; estimate_subject_height: with FHD=1.87 m, C7 only=1.61 m
stature 1.75 m (expected scale 1.000): default-args scale=1.000; shank pair=1.001; upper-arm pair=1.240; shank + one missing pair=1.001; estimate_subject_height: with FHD=2.10 m, C7 only=1.81 m
stature 2.00 m (expected scale 1.143): default-args scale=1.000; shank pair=1.144; upper-arm pair=1.417; shank + one missing pair=1.072; estimate_subject_height: with FHD=2.39 m, C7 only=2.06 m
```

## Why It Is Wrong

A scaling stage that returns 1.0 for a 1.55 m and a 2.00 m subject has not scaled anything, and nothing tells
the user. Segment masses and inertias scale with roughly the third to fifth power of length, so an unscaled
model for a 2.00 m golfer misstates joint torques by tens of percent. The fallback proportion and the
averaging of placeholder 1.0 values turn missing information into a biased number.

## Impact

Inverse kinematics marker residuals and inverse-dynamics torques downstream are computed on a generic-size
model while the run metadata says scaling succeeded.

## Fix Specification

1. `scale_skeleton`: if `segment_pairs` is `None` or empty, raise `ValueError("segment_pairs is required ...")`.
   In `orchestrator.py`, when the scaling stage is enabled without pairs, fail the stage with that message;
   when scaling is intentionally skipped, record `metadata["scaling"] = {"applied": False, "reason": ...}`.
   Fix the docstring at `:187`.
2. Change the pair specification to carry the segment explicitly:
   `segment_pairs: list[tuple[str, str, str]]` = `(proximal_marker, distal_marker, segment_name)`. Delete the
   marker-name lookup table. Unknown `segment_name` raises `ValueError`.
3. Take reference lengths from the skeleton being scaled (distance between the model's corresponding joint
   centres or marker sites) when available; use the stature-fraction table only when the caller passes
   `reference="stature_fraction"` together with a `reference_height_m`.
4. Remove the `0.15` fallback. A pair with missing markers or zero measured length is **excluded** from the
   average and listed in `metadata["scaling"]["pairs_skipped"]`; if no pair remains, raise.
5. Report per-pair scale factors and their spread; if `max/min` exceeds 1.15, add a warning entry (non-uniform
   scaling is a later feature; do not implement it here).
6. Correct the citation: label the table "Drillis & Contini (1966) segment-length fractions as tabulated in
   Winter, _Biomechanics and Motor Control of Human Movement_" and verify each number against that table
   before merging; remove entries that cannot be verified (`pelvis`, `torso`, `neck`, `head`).
7. `estimate_subject_height`: take an explicit `up_axis` argument; return a result object stating which
   markers were used; apply the head-top offset only when the highest marker is `C7`. Document the 0.82
   ratio's source or remove the function (it has no callers in `src/`).
8. Update the design-manual QMD section that describes scaling (`manuals/upstreamdrift`) in the same change,
   as AGENTS.md requires for modelling changes. Do **not** edit generated manual artifacts.

## Tests to Add

- `tests/unit/motion_pipeline/scaling/test_scale_skeleton.py`: three statures with shank and upper-arm pairs →
  global scale within 0.5 % of 0.886 / 1.000 / 1.143; no pairs → raises; one pair with a missing marker →
  excluded, result unchanged, listed in metadata; unknown segment name → raises.

## Acceptance Criteria

- [ ] `../evidence/UD-I/r12_scaling.py.txt` (adapted) reports scales 0.886 / 1.000 / 1.143 ± 0.005 for both shank and
      upper-arm pairs and raises for the default-argument call.
- [ ] No hard-coded fallback proportion remains.
- [ ] The citation matches the numbers used.

## Size and Dependencies

M. Independent.

## Reproduction Scripts

- [`r12_scaling.py.txt`](../evidence/UD-I/r12_scaling.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
