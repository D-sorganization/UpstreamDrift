# Comparing Swing Variations

Use the installed `vary` command or run
`python3 -m src.shared.python.swing_comparison.vary` from the checkout.

```sh
vary plan --preset baseline 125mph longer shorter
vary plan --tempo 0.95 1.05 --arc 0.88 1 1.12
vary plan --target-mph 110 115 120 125
vary compare swings.json baseline fast longer shorter
```

`plan` emits JSON requests for a flexible-shaft solver. The baseline keeps
the original timing, 125mph requests pre-contact clubhead speed, and longer
and shorter scale grip-center backswing arc by ±12%. A sweep combines each
tempo or target with each requested arc in order. Both preset lists and
numeric sweeps allow up to 1,024 requests. The solver must supply
the achieved speed, shaft states, loads and validity. Planning emits no
trajectories. Use actual bundle IDs with `compare` after solving.

## API

Send a JSON object to `POST /api/v1/swing-variations/compare`. Put a v1
`SwingVariationSet` in `collection` and an ordered list of two to sixteen
distinct IDs from that set in `bundle_ids`. IDs apply only to this request.
The route reads no files and retains no records. The shared report limits
on body size and nesting apply. Comparisons exceeding one million aligned
scalar values are rejected before interpolation.

The CLI and API return identical JSON. Each entry in `runs` retains the
bundle's metadata, including the original validity and specification hash.
Show `watermark` whenever present. The joint summary uses each actuator's
maximum absolute torque in N m over the original samples. Top and impact
markers retain their original phase and seconds from the first sample.

For `by_phase`, read the shared 101-point `phase` grid from zero to one.
For `by_time`, use the shared `time_s` grid through the longest swing.
Each coordinate is linearly interpolated between neighboring samples in
the corresponding axis. This assumes common coordinate order and continuous
angles. Use the original trajectory for dynamics. Times beyond the last
sample give null rows, allowing for relative rounding error of 1e-14 at
the endpoint. The time grid must increase strictly after rounding.
A 0.3 s endpoint otherwise disappeared when subtracting a
0.7 s start. Missing channels stay null. Failed solves keep their reason
and no curves. An all-failed selection has an empty physical time grid.

Run `python3 -m pytest tests/unit/api/test_swing_variations.py` to reproduce
the fixture comparison, request limits and CLI parity checks.
