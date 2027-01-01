# Impact-Aligned Flex Overlays

Run `fleet-render flex comparison@<commit> --config input.json --output frames`.
The output directory must be new. The input JSON has three fields.

- `records` contains ordered ShaftFitRecord v2 rows for a single delivery and
  face setup. Supply four records for a four-flex panel or one per desired curve.
- `clock_ms` is a strictly increasing display clock with zero and at least two
  frames on either side. For example, use `[-20, -10, 0, 10, 20]`.
- `tracks` maps each record label (otherwise flex name) to `time_s`,
  `impact_s`, `points_m` and `lead_mm`. Each sample has one set of
  butt-to-tip stations in the shared along, lead, droop basis and an independent
  signed tip lead. All tracks use the same station count.

Use `points_from_poses` with the sampled heads, world stations and shared
axis columns. The terminal site must match the mounted tip within 1 nm.
The renderer subtracts each impact time, requires finite `lead_at_impact_mm` on
every record (persisted by `FlexRow.record()` when a bend trace is present),
checks measured tip lead and interpolates linearly without extrapolation.
Horizontal metres and vertical millimetres share fixed bounds across all curves
and frames. The PNG gate checks the first and last frames, impact and its
neighbours before publishing. It verifies decoded pixels and projected station
coverage. No simulation runs.

Run `python3 -m pytest tests/unit/fleet_render/test_flex_overlay.py` to
reproduce the synthetic geometry and damaged-frame checks.
