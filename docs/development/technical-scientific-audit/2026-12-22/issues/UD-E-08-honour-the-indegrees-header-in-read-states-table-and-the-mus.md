# UD-E-08: Honour the `inDegrees` Header in `read_states_table` and the Muscle Pipeline

| Field                    | Value                                                                               |
| ------------------------ | ----------------------------------------------------------------------------------- |
| Audit ID                 | `UD-E-08`                                                                           |
| Severity                 | Medium                                                                              |
| Category                 | units                                                                               |
| Auditor Confidence       | Confirmed-Reproduced                                                                |
| Independent Verification | Not independently re-verified                                                       |
| Domain                   | [UD-E](../domains/UD-E.md) — OpenSim Engine Layer and Muscle Models                 |
| Suggested Issue Template | Physics                                                                             |
| Suggested Labels         | `physics`, `needs-triage`                                                           |
| Size                     | S                                                                                   |
| Suggested Assignee       | Low-level agent                                                                     |
| Wave                     | 2                                                                                   |
| Depends On               | None                                                                                |
| Related                  | None                                                                                |
| Shares Files With        | `UD-E-13`                                                                           |
| Owner Decision Needed    | No                                                                                  |
| Prior Coverage           | referenced in code as issue #16346 (the units module); this reader was not migrated |
| Baseline Commit          | `06eb3654b6e3`                                                                      |

## Locations

- `src/engines/physics_engines/opensim/python/musculoskeletal_pipeline.py` (lines 138, 138-152)
- `src/engines/physics_engines/opensim/python/musculoskeletal_solvers.py` (lines 318)
- `src/engines/physics_engines/opensim/python/musculoskeletal_swing.py` (lines 180-204, 195-201)
- `src/engines/physics_engines/opensim/python/osim46_units.py` (lines 1-8, 3-6)

## Problem

`read_states_table` parses `.sto`/`.mot` text, discards the whole header, and returns raw numbers. The
musculoskeletal pipeline then filters those numbers and writes them back with `inDegrees=no`. A motion file
in degrees — the default output of OpenSim's inverse-kinematics tool — is therefore relabelled as radians
(a factor of 57.3) with no error. `osim46_units.py` states that every reader in the engine resolves the
header through it; this one does not.

## Evidence

`osim46_units.py:3-6`: "Every reader in this engine resolves that header here, so the same file cannot be degrees to one consumer and radians to another."

`musculoskeletal_swing.py:195-201` (header skipped, nothing read from it):

```
        header_end = next(
            i for i, ln in enumerate(lines) if ln.strip().lower() == "endheader"
        )
    ...
    labels = lines[header_end + 1].split("\t")
    rows = [ln.split("\t") for ln in lines[header_end + 2 :] if ln.strip()]
```

`musculoskeletal_pipeline.py:138` and `:152`: `times, cols = swing.read_states_table(cfg.states_file)` … `coords_path = swing.write_sto(out / "coords.sto", tw, qw)` (default `in_degrees=False`).

Reproduction (`../evidence/UD-E/repro_units_filter.py.txt`): a `.mot` with `inDegrees=yes` and `knee_angle_r` ramping to 90:

```
read_states_table: knee_angle_r(t=1) = 90.0 (file says inDegrees=yes, i.e. 90 deg = 1.5708 rad)
write_sto header: ['inDegrees=no']  last row: 1	90
OpenSim reads the pipeline's coords.sto as inDegrees = no value = 90.0 rad  (= 5157 deg)
```

## Why It Is Wrong

OpenSim's convention: rotational columns are degrees when the header says `inDegrees=yes` (the module's own
docstring). The function's docstring explicitly accepts "a plain motion file", which is the degrees case. I
checked for a compensating conversion in `musculoskeletal_pipeline.py` lines 126-160 and in `map_coordinates`
/ `smooth_kinematics`; there is none.

## Impact

Running the muscle pipeline on an IK `.mot` produces joint angles 57.3 times too large; static optimisation
either fails or returns meaningless activations. With a states `.sto` (radians) the result is correct, which
is why the defect is not visible on the committed example inputs.

## Fix Specification

1. In `osim46_units.py` add `header_in_degrees(header_lines: Sequence[str], *, default: bool | None = None) -> bool`
   that finds a line matching `inDegrees=<value>` (case-insensitive key, whitespace-tolerant), applies the
   existing `_FLAGS` mapping, raises `OpenSimUnitHeaderError` on any other value, and returns `default`
   (or raises when `default is None`) if the key is absent.
2. Change `read_states_table` to return a third element `in_degrees: bool`, computed with
   `header_in_degrees(lines[:header_end], default=False)` (OpenSim's own default for a header-less file is
   radians: `Storage(...).isInDegrees()` is `False` on 4.6). Update the two callers
   (`musculoskeletal_pipeline.py:138`, `musculoskeletal_solvers.py:318`) for the new arity.
3. In `musculoskeletal_pipeline.py`, after mapping columns, if `in_degrees` is true convert every column whose
   model coordinate has `getMotionType() == opensim.Coordinate.Rotational` with `np.radians` **before**
   filtering. Leave translational and coupled coordinates untouched.
4. Record `"source_in_degrees": bool` in the pipeline's coordinate-mapping receipt (the dictionary built
   near line 300).
5. Do not add a heuristic that guesses the unit from value ranges.

## Tests to Add

- `tests/unit/engines/opensim/test_states_table_units.py` (no OpenSim needed for the first two):
  - `test_read_states_table_reports_degrees`: file with `inDegrees=yes` returns `in_degrees is True`.
  - `test_invalid_header_value_raises`: `inDegrees=maybe` raises `OpenSimUnitHeaderError`.
  - `test_pipeline_converts_rotational_columns` (`requires_opensim`): same motion written once in degrees and once in radians yields identical `coords.sto` to 1e-9.

## Acceptance Criteria

- [ ] `grep -rn "endheader" src/engines/physics_engines/opensim/python` shows no reader that ignores `inDegrees`.
- [ ] The degrees and radians inputs give identical pipeline kinematics.
- [ ] The docstring claim in `osim46_units.py` is true for every text reader in the engine tree (also check `tour_matching/polynomial_profile.py:343`, which I did not read).

## Size and Dependencies

S–M. Independent.

## Reproduction Scripts

- [`repro_units_filter.py.txt`](../evidence/UD-E/repro_units_filter.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
