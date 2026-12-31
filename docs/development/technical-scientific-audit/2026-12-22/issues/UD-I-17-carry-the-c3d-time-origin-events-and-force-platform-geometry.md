# UD-I-17: Carry the C3D Time Origin, Events and Force-Platform Geometry Through Both Reader Paths

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-17`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | implementation-bug                                                                                            |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Not independently re-verified                                                                                 |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Bug                                                                                                           |
| Suggested Labels         | `bug`, `needs-triage`                                                                                         |
| Size                     | M                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | `UD-I-05`, `UD-I-16`                                                                                          |
| Shares Files With        | `UD-I-05`, `UD-I-16`                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none in this module (F-UD-017 covers timestamp handling in a different C3D consumer)                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Locations

- `rust_core/upstream-mocap-io/src/c3d.rs` (lines 143-149, 552, 96-97, 97)
- `src/shared/python/motion_pipeline/sources/c3d_adapter.py` (lines 297)

## Problem

Several pieces of C3D metadata needed to align markers with events and force plates are dropped or
mis-handled:

1. **Time origin.** The header's first-frame number is read only to count frames. Timestamps are `fi / fps`
   starting at zero. Event times in a C3D file are on the trial clock on which frame 1 is t = 0, so for a
   cropped file (first frame > 1) events and marker frames are offset by `(first_frame − 1) / fps`.
2. **Events.** `EVENT:LABELS` and `EVENT:CONTEXTS` are accepted only as two-dimensional character arrays. A
   file with a single event stores them one-dimensionally and the events are silently dropped.
3. **Reader asymmetry.** The Rust path returns events, analog data and force-platform parameters in metadata;
   the ezc3d path returns none of them. The same file yields different metadata depending on the backend.
4. **Force-platform geometry.** `CORNERS` and `ORIGIN` are returned in file units while marker positions are
   converted to metres.
5. **Frame rate.** When neither `POINT:RATE` nor the header rate is present the Rust reader returns 30.0;
   the Python side requires a declared rate (`allow_default=False`) but cannot tell that 30.0 was invented.
6. **Processor type.** `0x55` (DEC) is treated as big-endian. DEC files are little-endian with VAX floating
   point; the file header comment (lines 9–11) and the code comment (line 85) also contradict each other.

## Evidence

`c3d_adapter.py:297`:

```python
                frame_ctor(timestamp=fi / fps, markers=markers, frame_index=fi)
```

`c3d.rs:552`:

```rust
                    "LABELS" if element_size == -1 && dims.len() == 2 => {
```

`c3d.rs:143-149`:

```rust
    let fps = if params.fps > 0.0 {
        params.fps
    } else if fps_header > 0.0 {
        fps_header
    } else {
        30.0
    };
```

`c3d.rs:96-97`:

```rust
        0x54 => Endian::Little,     // Intel
        0x55 | 0x56 => Endian::Big, // DEC / SGI MIPS — both treated as BE for our purposes
```

Reproduction: `../evidence/UD-I/r05_make_c3d.py.txt` writes one event (`Impact`, 1.05 s) with ezc3d, which reads it back
(`EVENT:TIMES [0. 1.04999995]`). The compiled crate (`rs_probe`) returns `events=[]` for the same file, and
for `cropped_first101.c3d` (header first frame 101) exposes no first-frame value.

## Why It Is Wrong

Impact, top-of-backswing and foot-contact events are how trials are segmented; losing or shifting them by the
crop offset mis-aligns every phase-based metric. Mixed units between markers (metres) and plate corners
(millimetres) invalidate any centre-of-pressure-to-marker comparison. A fabricated 30 Hz rate defeats the
adapter's own "rate must be declared" contract.

## Impact

Event-based segmentation and force-plate registration from C3D are unreliable on the Rust path and absent on
the ezc3d path. Items 1, 4, 5 and 6 were not exercised with real files in this audit (see Open Questions).

## Fix Specification

1. Rust: return `first_frame` (1-based) and `fps_source` (`"point_rate" | "header" | "default"`) from
   `parse_c3d`. Python: raise `AdapterContractError` when `fps_source == "default"`.
2. Python (both paths): set `timestamp = (first_frame - 1 + fi) / fps`, keep `frame_index = fi`, and store
   `metadata["first_frame"]` and `metadata["time_origin"] = "c3d_trial_clock"`. Add a constructor option
   `zero_based_time: bool = False` for callers that need the old behaviour; when used, shift event times by
   the same offset so they stay aligned.
3. Rust: accept one-dimensional character arrays for `EVENT:LABELS`/`CONTEXTS` (single string). Convert
   `EVENT:TIMES` rows `[minutes, seconds]` to seconds if not already done; add a test.
4. Python ezc3d path: populate `events`, `analog` and `force_platforms` metadata with the same schema as the
   Rust path (factor the normalisers so both paths share them).
5. Scale `CORNERS` and `ORIGIN` to metres with the point unit scale (after UD-I-05) and add
   `metadata["force_platforms"][i]["length_unit"] = "m"`.
6. Processor type: map `0x55` to a new `Endian::LittleDecFloat` handling (little-endian integers, VAX F
   floats), or return `ParseError::Format("DEC processor type not supported")` so the adapter falls back to
   ezc3d. Fix the comments. Do **not** silently read DEC files as big-endian.

## Tests to Add

- Rust and Python: a file with one event → one event returned, time 1.05 s.
- A cropped file (first frame 101, 100 Hz) → first timestamp 1.00 s; event at 1.05 s lies at frame index 5.
- Parity: metadata keys identical between Rust and ezc3d paths for the same file.
- A header-only file without rates → adapter raises.
- A synthetic header with processor byte `0x55` → falls back or errors, never returns data.

## Acceptance Criteria

- [ ] `rs_probe` prints the `Impact` event for the audit fixtures.
- [ ] Marker timestamps and event times share one clock in both paths.
- [ ] Force-platform corners are in metres whenever marker positions are.

## Size and Dependencies

M. Same crate rebuild as UD-I-05 and UD-I-16. Reduces, but does not close, #8865.

## Reproduction Scripts

- [`r05_make_c3d.py.txt`](../evidence/UD-I/r05_make_c3d.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
