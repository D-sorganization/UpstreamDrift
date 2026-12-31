# UD-I-16: Apply Channel Scale, General Scale and Offset to Float-Stored C3D Analog Data in the Rust Reader

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-16`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | units                                                                                                         |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Not independently re-verified                                                                                 |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Physics                                                                                                       |
| Suggested Labels         | `physics`, `needs-triage`                                                                                     |
| Size                     | S                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | `UD-I-05`, `UD-I-17`                                                                                          |
| Shares Files With        | `UD-I-05`, `UD-I-17`                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Locations

- `rust_core/upstream-mocap-io/src/c3d.rs` (lines 743-750, 743-760)

## Problem

For integer-stored analog samples the Rust reader computes `(raw − offset) × scale × gen_scale`. For
float-stored samples it returns the raw stored value. The C3D format applies the same scaling to both
storage types.

## Evidence

`c3d.rs:743-750`, `:756-759`:

```rust
                let raw_value = if float_mode {
                    let off = analog_start + linear_idx * 4;
                    if buf.len() < off + 4 {
                        return Err(ParseError::Format(
                            "C3D analog data truncated (float)".into(),
                        ));
                    }
                    endian.read_f32(&buf[off..off + 4])
...
                    let raw = endian.read_i16(&buf[off..off + 2]);
                    let offset = params.offsets.get(channel_idx).copied().unwrap_or(0);
                    let scale = params.scales.get(channel_idx).copied().unwrap_or(1.0);
                    (raw as f32 - offset as f32) * scale * params.gen_scale
```

Reproduction: `../evidence/UD-I/r05_make_c3d.py.txt` writes a float-storage file with ezc3d (channels 800 N and
−12000 N·mm, `ANALOG:SCALE = [0.5, 2.0]`). ezc3d reads back:

```
scaled_analog | header first/last frame: 0 9 | float storage (scale<0): True | ezc3d analog ch0,ch1 = [   800. -12000.] | ANALOG:SCALE [0.5 2. ] | ...
```

The compiled repository crate (`rs_probe`) reads:

```
  analog labels=["Fz1", "Mx1"] units=["N", "Nmm"] rate=1000 first sample=[1600.0, -6000.0]
```

## Why It Is Wrong

The stored float is the pre-scale value; the physical value is `(stored − OFFSET) × SCALE × GEN_SCALE`
regardless of storage type (C3D format specification, ANALOG group; ezc3d implements it this way, as the
round trip shows).

## Impact

Force-plate and EMG channels from float-format C3D files (the usual format written by current capture
software) are wrong by each channel's scale factor whenever it is not 1, on the Rust path only. The values
flow into `metadata["analog"]` of the trajectory.

## Fix Specification

1. In the float branch apply `(value − offset as f32) × scale × params.gen_scale` with the same lookups as the
   integer branch.
2. Handle `ANALOG:FORMAT = "UNSIGNED"` offsets (interpret offsets as `u16`) if the parameter is present; add
   the parameter to the parser.
3. Add a Rust test that parses the bytes of a small float-storage fixture with non-unit scales and asserts the
   physical values. Generate the fixture with ezc3d (script in `rust_core/upstream-mocap-io/tests/`), commit
   the bytes, and record the generator command in the test.
4. Do **not** special-case `scale == 1.0`.

## Tests to Add

- Rust: the fixture above → `[800.0, -12000.0]`.
- Python parity test (wheel required): analog first sample equal between Rust path and ezc3d for the fixture.

## Acceptance Criteria

- [ ] `rs_probe data/scaled_analog.c3d` prints `first sample=[800.0, -12000.0]`.
- [ ] Integer-storage behaviour unchanged (existing tests pass).

## Size and Dependencies

S. Same crate as UD-I-05 and UD-I-17; one rebuild can carry all three.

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
