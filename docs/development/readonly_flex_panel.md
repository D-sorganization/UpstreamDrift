# Read-Only Flex Panel

Run the offline WP7 export with a JSON array of ShaftFitRecord v2 rows
or a fleet-render flex configuration containing `records`.

```sh
python3 -m src.shared.python.clubfitting.flex_panel records.json panel.html
```

Open the new file in a browser. The export needs no scripts or network access.
It uses the input order and full recorded precision. On desktop the markers
span the smallest to largest measured loft in this comparison. A dash marks
a missing observation. The default static loft comes from the neutral setup.
A sleeve shows its recorded index and angle. A synthetic override shows
absolute loft and face angle separately.

Delivered loft uses `delivered_loft_deg` or the face elevation at impact
(`shot_dynamic_loft_deg` from the flat sweep, or `dynamic_loft_deg` from
the impact card). These measurements must agree when supplied together.
The shaft deflection delta alone cannot establish absolute loft.

To include an existing ranking, pass the corresponding WP7 ClubResponse
sequence to
`readonly_flex_view.build_flex_view(records, responses=..., primary_metric=...)`.
Use comparison labels as record IDs. Ties come from the Swing Report view, so
overlapping primary-metric bands show as tied. A row reads Feasible only when
the record met both the torque and range-of-motion limits, Infeasible when it
broke one, and Feasibility unknown otherwise. The resulting immutable snapshot
can be passed to `flex_panel.render_flex_panel`. No simulation or ranking runs.

This export is not yet wired into the Swing Report or a GUI (issue #18069).

Run `python3 -m pytest tests/unit/clubfitting/test_flex_panel.py` and
`python3 scripts/check_dependency_direction.py` to check the contracts.
