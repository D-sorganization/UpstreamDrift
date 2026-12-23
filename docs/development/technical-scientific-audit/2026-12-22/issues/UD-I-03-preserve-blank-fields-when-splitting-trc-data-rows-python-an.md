# UD-I-03: Preserve Blank Fields When Splitting TRC Data Rows (Python and Rust)

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-03`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | implementation-bug                                                                                            |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Confirmed by independent verifier                                                                             |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Bug                                                                                                           |
| Suggested Labels         | `bug`, `needs-triage`                                                                                         |
| Size                     | S                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | `UD-I-01`                                                                                                     |
| Shares Files With        | `UD-I-05`                                                                                                     |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Ran a TRC file with one blank triple through the Python parser and through the repository's Rust reader, built from a copy of the crate. Both report `RASI` at `SACR`'s position and drop `SACR`. OpenSim 4.6 reads the same file correctly, giving NaN for `RASI` and leaving `SACR` in place, so blanks are valid input. **Correction:** the statement that OpenSim exports write blanks is wrong for 4.6, whose writer emits `nan`, which this parser handles. The repository's own TRC writer also emits `nan`, specifically to avoid this shift. Pose2Sim 0.10.51 leaves blanks only with a non-default gap option. No TRC file in the repository has blank fields. **Severity lowered to Medium:** the error is silent and serious, but it needs a third-party file with blank cells.

## Locations

- `rust_core/upstream-mocap-io/src/trc.rs` (lines 91)
- `src/shared/python/motion_pipeline/sources/trc_adapter.py` (lines 184)

## Problem

TRC is tab-delimited and writes an occluded marker as three empty fields. Both parsers split data rows on any
whitespace, which collapses consecutive tabs. Every coordinate after the first blank marker moves three
columns to the left: the blank marker receives the next marker's position and the last marker is dropped.

## Evidence

`trc_adapter.py:184`:

```python
            tokens = stripped.split()
```

`trc.rs:91`:

```rust
        let tokens: Vec<&str> = s.split_whitespace().collect();
```

Reproduction `../evidence/UD-I/r04_trc_blank.py.txt` (markers `LASI, RASI, SACR`; frame 2 has three blank fields for
`RASI`; `SACR = (0.7, 0.8, 0.9)`). Actual output, Python parser:

```
{'LASI': (0.1, 0.2, 0.3), 'RASI': (0.7, 0.8, 0.9)}
```

Same file through the compiled Rust crate (`rs_probe`), frame row:

```
[0.1, 0.2, 0.3, 0.70000005, 0.8, 0.90000004, NaN, NaN, NaN]
```

## Why It Is Wrong

`RASI` was not observed in that frame; the parser reports it at `SACR`'s position and reports `SACR` as missing.
Marker identity is lost without any error.

## Impact

Any TRC export with occlusions (OpenSim, Vicon and Qualisys exports all write blanks) yields teleporting
markers. Downstream filtering then smooths the jump into neighbouring frames.

## Fix Specification

1. Python (`trc_adapter.py`, both the pure parser at `:184` and the Rust-assisted time re-read at `:266`):
   if the raw line contains a tab, split with `line.rstrip("\r\n").split("\t")` and keep empty strings; else
   fall back to `split()`.
2. Expected field count is `2 + 3 * n_markers` (frame number, time, coordinates). Accept trailing empty
   fields beyond that count. If fewer fields remain after the tab split, raise `AdapterContractError` naming
   the row number and the counts. With the whitespace fallback, a count other than exactly the expected one
   also raises.
3. An empty or non-numeric coordinate field marks that marker missing for that frame (key absent, as today).
4. Rust (`trc.rs:91`): same rule — split on `'\t'` when the line contains one, keep empty tokens, emit NaN for
   empty fields, return `ParseError::Format` on a short row.
5. Do **not** guess which marker is missing from a short whitespace-split row.

## Tests to Add

- `tests/unit/motion_pipeline/sources/test_trc_blank_fields.py`: the three-marker file above → frame 2 has
  `LASI` and `SACR` with their own coordinates and no `RASI`; a space-delimited complete file still loads; a
  space-delimited row with a missing triple raises.
- Rust unit test in `trc.rs` with the same content; Python/Rust parity test (skipped without the wheel).

## Acceptance Criteria

- [ ] `../evidence/UD-I/r04_trc_blank.py.txt` prints `SACR: (0.7, 0.8, 0.9)` and no `RASI` for frame 2.
- [ ] The Rust probe row reads `[0.1, 0.2, 0.3, NaN, NaN, NaN, 0.7, 0.8, 0.9]`.
- [ ] Short rows raise in both implementations.

## Size and Dependencies

S. Independent; pairs naturally with UD-I-01 (what happens to the missing marker afterwards).

## Reproduction Scripts

- [`r04_trc_blank.py.txt`](../evidence/UD-I/r04_trc_blank.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
