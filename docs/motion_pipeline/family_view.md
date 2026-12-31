# Swing Family Comparison View

Use `swing_comparison.family_view.compare_family(entries, selection)` after
loading the WP-11 records. Each `FamilyEntry` pairs a record with an optional
WP-1 bundle. Set the bundle ID to the record ID and the spec hash to the
digest of the requested parameters or, for speed and arc requests alone, to
the WP-1 `SwingVariationSpec` digest. A missing trace, an unrun request or a
failed solve has no curves. Preserve the returned fixture watermark.

`Selection` pins a baseline by record ID even outside the selected club,
axis or validity badge. A composed case matches each changed axis. Speed
covers both tempo and target requests. The default overlays are the first
three matches in input order. Pass explicit `overlay_ids` to change the
order or an empty tuple to show only the pin. Reissue the selection with
`phase` between 0 and 1 for linearly interpolated cursors. The returned
series preserve the individual normalized top and impact phases. Body
coordinates use the source model order and SI units.

Show each absolute joint peak in N·m. The dimensionless diagnostic equals
the peak divided by the pinned peak, minus the measured retiming factor
squared. A null residual displays as a blank cell. It requires the same
unretimed path, shaft, pipeline, source and channel layout, uniform timing,
a native-speed reference and a denominator above 1e-9 N·m. Comparing
unrelated models requires an external joint mapping. No loads are predicted.

Reproduce with `python3 -m pytest tests/unit/swing_comparison/test_family_view.py`.
The view serializes as version 1.0. Client wiring remains subject to the
[GUI freeze](../governance/gui-freeze-amendment-2026-12-24.md).
