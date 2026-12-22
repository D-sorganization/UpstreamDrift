# UD-I-02: Parse BVH Channels and Offsets Instead of Assuming Three XYZ Rotations per Joint

| Field                    | Value                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-I-02`                                                                                                     |
| Severity                 | High                                                                                                          |
| Category                 | implementation-bug                                                                                            |
| Auditor Confidence       | Confirmed-Reproduced                                                                                          |
| Independent Verification | Confirmed by independent verifier                                                                             |
| Domain                   | [UD-I](../domains/UD-I.md) — Motion Capture, Signal Processing, Force Plates, Pose Estimation and Capture Rig |
| Suggested Issue Template | Bug                                                                                                           |
| Suggested Labels         | `bug`, `needs-triage`                                                                                         |
| Size                     | M                                                                                                             |
| Suggested Assignee       | Low-level agent                                                                                               |
| Wave                     | 1                                                                                                             |
| Depends On               | None                                                                                                          |
| Related                  | None                                                                                                          |
| Shares Files With        | None                                                                                                          |
| Owner Decision Needed    | No                                                                                                            |
| Prior Coverage           | none (the Rust module comment acknowledges the behaviour as "legacy")                                         |
| Baseline Commit          | `06eb3654b6e3`                                                                                                |

## Verification Notes (Read First)

Written by the reviewer who tried to refute this finding. Where these notes disagree with the text below, the
notes govern.

Wrote a separate BVH reader from the format definition and compared it with `BVHAdapter`. On a three-joint file all 9 joint/axis values were wrong. On the repository's own `sample.bvh`, 9 of 15 were wrong in the frame tested (the other 6 are zero in both). Root translation is read as rotation, each joint receives its parent's values, and all offsets are zero, with no warning. Reach is limited: nothing outside the `sources` package uses the adapter, and the full pipeline fails loudly on BVH at the scaling stage. High is kept because BVH is documented as supported and every standard file loads wrongly. **Addition to the fix:** `End Site` is not pushed on the joint stack, but its closing brace pops it. In a three-branch test, the second and third branches lost their parent `Hips`. Step 1 must handle `End Site`, or its offset will also overwrite the parent joint's.

## Locations

- `rust_core/upstream-mocap-io/src/bvh.rs` (lines 182-197, 9-12)
- `src/shared/python/motion_pipeline/sources/bvh_adapter.py` (lines 143-147, 186-228, 262-266)
- `tests/data/motion_pipeline/golden/sample.bvh`
- `tests/integration/motion_pipeline/test_loader_golden_roundtrip.py`

## Problem

`_parse_hierarchy` reads only `ROOT`, `JOINT`, `End Site` and braces. It ignores every `CHANNELS` and `OFFSET`
line, so each joint gets the `JointDef` defaults: three rotation axes `X, Y, Z` and a zero offset.
`_parse_motion` then converts **every** value in a motion row from degrees to radians and truncates the row to
`3 × number_of_joints` values. A standard BVH has six channels on the root (three translations, then three
rotations) and declares its own rotation order (commonly `Zrotation Xrotation Yrotation`).

## Evidence

`bvh_adapter.py:262-266`:

```python
            if len(values) < num_dofs:
                values.extend([0.0] * (num_dofs - len(values)))
            elif len(values) > num_dofs:
                values = values[:num_dofs]
            q = [float(np.deg2rad(v)) for v in values]
```

`rust_core/upstream-mocap-io/src/bvh.rs:9-12`:

```rust
//! The Python facade owns construction of the `SkeletonRig` and the
//! degree→radian conversion of rotational channels (the Python adapter
//! converts *all* channels via `np.deg2rad`, which is the existing legacy
//! behaviour we must preserve byte-for-byte). The Rust side therefore
```

Reproduction `../evidence/UD-I/r13_bvh.py.txt data/std.bvh` (three joints `Hips → Spine → Head`; root
`CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation`; children
`CHANNELS 3 Zrotation Xrotation Yrotation`; non-zero `OFFSET`s; first motion row
`10.0 95.0 -30.0 1.0 2.0 3.0 11.0 12.0 13.0 21.0 22.0 23.0`). Actual output:

```
joints: {'Hips': (['X', 'Y', 'Z'], [0.0, 0.0, 0.0]), 'Spine': (['X', 'Y', 'Z'], [0.0, 0.0, 0.0]), 'Head': (['X', 'Y', 'Z'], [0.0, 0.0, 0.0])}
num_dofs: 9 | values per motion row in file: 12
  q[Hips.X] =   10.000 (reported as rotation, rad=0.1745)
  q[Hips.Y] =   95.000 (reported as rotation, rad=1.6581)
  q[Hips.Z] =  -30.000 (reported as rotation, rad=-0.5236)
  q[Spine.X] =    1.000 (reported as rotation, rad=0.0175)
  q[Spine.Y] =    2.000 (reported as rotation, rad=0.0349)
  q[Spine.Z] =    3.000 (reported as rotation, rad=0.0524)
  q[Head.X] =   11.000 (reported as rotation, rad=0.1920)
  q[Head.Y] =   12.000 (reported as rotation, rad=0.2094)
  q[Head.Z] =   13.000 (reported as rotation, rad=0.2269)
file truth: Hips pos=(10, 95, -30) [length units]; Hips rot Z,X,Y=(1,2,3) deg; Spine Z,X,Y=(11,12,13); Head Z,X,Y=(21,22,23)
```

The repository's own golden fixture `tests/data/motion_pipeline/golden/sample.bvh` has exactly this layout
(root with six channels, `Zrotation Xrotation Yrotation`). The test that loads it,
`tests/integration/motion_pipeline/test_loader_golden_roundtrip.py`, asserts only the returned type, frame count
and monotonic timestamps, so it cannot see wrong values.

## Why It Is Wrong

The BVH format defines, per joint, how many values it owns in each motion row and what each one means. Reading
the root position (centimetres or inches) as three rotations, giving each joint its parent's angles, dropping
the last joint, and labelling a Z-X-Y triple as X-Y-Z yields a pose unrelated to the recording. Zero offsets
remove all segment lengths.

## Impact

Every standard BVH file (Rokoko, Move.ai, Blender exports — the sources the module docstring names) loads
without error and produces wrong joint angles for every joint. `docs/motion_pipeline/formats.md:9` lists BVH
as supported.

## Fix Specification

1. In `_parse_hierarchy` parse `OFFSET x y z` into `tpose_offset` for the joint on top of the stack, and
   `CHANNELS n name...` into (a) the joint's rotation `axes`, in file order, from the `?rotation` names and
   (b) a per-joint list of channel kinds (`"tx" | "ty" | "tz" | "rx" | "ry" | "rz"`) kept in a private
   structure returned alongside the rig. Raise `ValueError` for an unknown channel name or a count mismatch.
2. Build one flat channel layout (joint, kind) in hierarchy order. A motion row must contain exactly
   `len(layout)` values; otherwise raise `ValueError` naming the row. Remove the pad/truncate logic.
3. Convert only rotation channels with `np.deg2rad`. Put them in `q` in layout order, so `q` length equals
   `skeleton.num_dofs`.
4. Translation channels must not enter `q`. Check `contracts.py` `JointStateFrame` for a root-translation
   field; if one exists use it, otherwise store the `(frames, 3)` root translation in
   `JointTrajectory.metadata["root_translation"]` with `metadata["root_translation_units"]` set from a new
   constructor argument `length_unit: str | None = None` (`None` → `"unknown"`, values left unscaled).
5. Record the true per-joint rotation order in `metadata["rotation_order_by_joint"]`; drop the constructor
   default `rotation_order="XYZ"` from the metadata unless it matches the file.
6. `_load_via_rust`: the Rust parser already reads `CHANNELS` (`bvh.rs:182-197`). Use the same layout to split
   its raw matrix; delete the pad/truncate block at `bvh_adapter.py:143-147`. Update the `bvh.rs` module
   comment.
7. Do **not** keep a compatibility mode that reproduces the old numbers.

## Tests to Add

- `tests/unit/motion_pipeline/sources/test_bvh_channels.py` using the three-joint file above: assert
  `rig.joints["Hips"].axes == ["Z", "X", "Y"]`, `tpose_offset` of `Spine == [0, 20, 0]`,
  `np.degrees(frame0.q) == [1, 2, 3, 11, 12, 13, 21, 22, 23]`, root translation `(10, 95, -30)` in metadata;
  a row with 11 values raises; a root with 3 channels (rotation only) loads.
- Extend `test_loader_golden_roundtrip.py` with a value assertion for `sample.bvh` (first frame, two joints).
- Parity test: Rust and Python paths return identical `q` for the same file (skipped without the wheel).

## Acceptance Criteria

- [ ] `../evidence/UD-I/r13_bvh.py.txt data/std.bvh` prints Hips rotations 1, 2, 3; Spine 11, 12, 13; Head 21, 22, 23.
- [ ] No translation value is converted with `deg2rad` or stored in `q`.
- [ ] Malformed rows raise instead of being padded or truncated.

## Size and Dependencies

M. Independent.

## Reproduction Scripts

- [`r13_bvh.py.txt`](../evidence/UD-I/r13_bvh.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
