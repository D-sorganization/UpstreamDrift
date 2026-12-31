# UD-I-05: Make the Rust Readers Scale Every Unit Token That the Python Gate Trusts

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-05`                                                                                                     |
| Severity                 | Medium                                                                                                        |
| Category                 | units                                                                                                         |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Confirmed by independent verifier                                                                             |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Physics                                                                                                       |
| Suggested Labels         | `physics`, `needs-triage`                                                                                     |
| Size                     | S                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 2                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | `UD-I-16`, `UD-I-17`                                                                                          |
| Shares Files With        | `UD-I-03`, `UD-I-16`, `UD-I-17`                                                                               |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none                                                                                                          |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Built the Rust reader from a copy of the crate and drove it through the repository's own adapters. A C3D file with units `millimeters` loads as (100, 200, 300) m with the wheel and (0.1, 0.2, 0.3) m without it. TRC files behave the same for `millimeters`, `Millimeters` and `millimetres`. `mm`, `m`, `meters`, `cm` and `centimeters` agree on both paths. The Dockerfile and `install.sh` install the wheel, and the C3D upload route uses this adapter, so the fault is reachable. **Severity lowered to Medium:** it needs an unusual spelling, since C3D and TRC files normally say `mm` or `m`, and a factor of 1000 is conspicuous. The proposed interim token list is sound.

## Locations

- `rust_core/upstream-mocap-io/src/c3d.rs` (lines 207-211)
- `rust_core/upstream-mocap-io/src/trc.rs` (lines 76)
- `src/shared/python/motion_pipeline/sources/_unit_contracts.py` (lines 43-47)

## Problem

The Rust C3D and TRC readers convert positions to metres only when the unit string starts with `"mm"`; any
other string is left unscaled. The Python facade decides whether to trust the Rust output with
`RUST_PRE_SCALED_SAFE_UNITS`, defined as every token whose scale is 0.001 or 1.0. That set includes
`millimeter`, `millimeters`, `millimetre`, `millimetres` — none of which start with `"mm"`. For those files the
Rust output is still in millimetres and Python accepts it as metres.

## Evidence

`c3d.rs:207-211`:

```rust
    let unit_scale: f32 = if units_for_scale.to_ascii_lowercase().starts_with("mm") {
        0.001
    } else {
        1.0
    };
```

`_unit_contracts.py:43-47`:

```python
RUST_PRE_SCALED_SAFE_UNITS = frozenset(
    token
    for token, contract in _SPATIAL_UNITS.items()
    if contract.scale_to_meters in {0.001, 1.0}
)
```

Reproduction: `../evidence/UD-I/r05_make_c3d.py.txt` writes `data/units_millimeters.c3d` with ezc3d
(`POINT:UNITS = "millimeters"`, first marker at 100, 200, 300 mm). The compiled crate (`rs_probe`) returns:

```
units="millimeters"  first marker xyz = [100.0, 200.0, 300.0]
```

i.e. unscaled. `require_rust_prescaled_units_are_trusted("millimeters", ...)` returns without raising
(`_SPATIAL_UNITS["millimeters"].scale_to_meters == 0.001`), so `C3DAdapter._load_via_rust` emits a marker at
(100, 200, 300) **metres**. For `units_cm.c3d` Rust also returns unscaled values, but the gate rejects `cm`
and the adapter falls back to ezc3d, which is correct.

## Why It Is Wrong

Two components each assume the other normalised the units. The trust list is derived from the Python scale
table rather than from what the Rust code actually implements.

## Impact

With the native wheel installed (CI builds it; extras `mocap-io` in `pyproject.toml`), a C3D or TRC file that
spells out millimetres loads 1000 times too large, with `unit_system` reported as metres. Without the wheel
the same file loads correctly, so results depend on the installation.

## Fix Specification

1. Rust (`c3d.rs`, `trc.rs`): replace the `starts_with("mm")` test with one shared function
   `unit_scale_to_m(units: &str) -> Option<f32>` matching, case-insensitively and after trimming:
   `mm|millimeter|millimeters|millimetre|millimetres → 0.001`, `cm|centimeter|centimeters|centimetre|centimetres → 0.01`,
   `m|meter|meters|metre|metres → 1.0`, anything else → `None`. Apply the scale when `Some`; when `None`,
   leave values unscaled.
2. Return two extra fields from `parse_c3d`/`parse_trc` in `bindings.rs`: `unit_scale_applied: float` (1.0
   when none) and `units_recognized: bool`.
3. Python (`_unit_contracts.py`, both adapters): trust the Rust coordinates only when `units_recognized` is
   true **and** `unit_scale_applied` equals the Python contract's `scale_to_meters`; otherwise raise
   `AdapterContractError` (which already triggers the ezc3d/Python fallback).
4. Interim guard, to ship before the wheel is rebuilt: when the Rust result lacks `unit_scale_applied`, trust
   only the tokens `{"mm", "m", "meter", "meters", "metre", "metres"}`.
5. Scale `FORCE_PLATFORM` `CORNERS` and `ORIGIN` by the same factor, or return them explicitly labelled with
   their unit (see UD-I-17).
6. Do **not** fix this by removing tokens from `_SPATIAL_UNITS`; the pure-Python paths handle them correctly.

## Tests to Add

- Rust unit tests for `unit_scale_to_m` covering every token and an unknown one.
- `tests/unit/motion_pipeline/sources/test_unit_contracts.py`: for each of the 15 tokens, a fake Rust result
  with the old shape (no `unit_scale_applied`) is trusted only for the six interim tokens; with the new shape,
  trusted exactly when the scales agree.
- Parity test (wheel required): a C3D written with `POINT:UNITS = "millimeters"` loads to the same metres
  through Rust and ezc3d paths.

## Acceptance Criteria

- [ ] `rs_probe` on `data/units_millimeters.c3d` prints `[0.1, 0.2, 0.3]`.
- [ ] No unit token can pass the Python gate while the Rust side applied a different scale.

## Size and Dependencies

S. Rust rebuild required. Related: UD-I-16, UD-I-17 (same crate).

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
