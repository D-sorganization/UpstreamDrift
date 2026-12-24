# Shared Infrastructure Directory (Part 3/3)

Part of the [Shared Infrastructure Directory](../shared-infrastructure.md) index.

## AffineDrift Comparison Fixtures

`src/shared/python/affine_drift/` (#15800) owns the public AffineDrift replay data. `fixture_exporter.export_affinedrift_fixture` publishes two impact-aligned runs as the allowlisted `affinedrift-compare/v1` fixture (<300 KB, no simulation archive references) and `validate_affinedrift_fixture` gates it. `viewer_fixture.to_viewer_fixture` derives the `affinedrift_compare.v1` data the React `AffineDriftCompareViewer` reads from a validated export, so every time, angle, joint and event it draws is an exported value; labels and the trunk-angle channel come from `viewer_fixture_settings.json`. `validate_viewer_fixture` refuses everything the viewer's TypeScript parser throws on, and `write_viewer_fixture` writes the converted file under the same ceiling. Checks raise `FixtureSchemaError` (a `ValueError`) and survive `python -O`. Do not hand-author viewer fixtures or add a second converter.

## Support Polygon Geometry

`src/shared/python/humanoid_character_builder/core/support_polygon.py` (#16997) owns the one finite XY coordinate contract (`require_xy`) shared by direct `SupportPolygon` construction, the footprint hull factory (`SupportPolygon.from_points`) and query points, plus the named `SupportState` (`SUPPORTING`, `DEGENERATE`, `NO_VERIFIED_HULL`) and the signed-margin queries. Construction is the hull builder: both entry paths store only the ordered convex hull, so an unordered set cannot masquerade as a polygon. A hull Qhull rejects splits by what the fallback can measure: when the SVD rank probe answers that the set is flat — second singular value at or below `_COLLINEAR_RANK_RTOL` (1e-12) times the first, on coordinate-scaled points — the canonical sorted flat list is kept and the state is `DEGENERATE`, a numerical rank decision under a named tolerance rather than a proof of exact collinearity; otherwise the result is an empty unsupported polygon carrying a typed `HullFailure` (`qhull_rejected`, `invalid_points`, or `rank_probe_failed` when the probe itself cannot run) rather than anonymous `[]` or an escaping `LinAlgError`. `contains` is exactly `distance_to_edge(point) >= 0.0` (the boundary is closed), and an outside margin is the explicit `-1.0` sentinel rather than an implied precision. The finiteness, containment and distance rules come from `model_generation.core._support_geometry`; do not add a second copy. `humanoid_character_builder.core.model` re-exports `SupportPolygon` for existing importers.

## CI Runner Routing Evaluator

`scripts/ci/runner_routing.py` resolves a workflow job's `runs-on` value to the concrete runner label GitHub would pick, for the expression subset the CI routing uses (`!`, `&&`, `||`, `==`, `!=`, string literals, `github.event.repository.private`, `vars.CI_RUNNER_MODE`). Tests assert on the resolved label instead of on the expression text, so a green assertion states which runner a job actually gets; anything outside that subset raises `ExpressionError` rather than passing vacuously. The closed sets of opt-in-hosted, sensitive-local, owner-pinned and vendored jobs are named in `tests/ci/test_fleet_runner_routing_offload.py`. Hosted execution is an explicit `vars.CI_RUNNER_MODE == 'hosted'` opt-in; publication, incident-reporting, credentialed and owner-pinned jobs stay on the local fleet lane.

## Closed-Form Weld Reference

`src/shared/python/simulation_backends/analytic_weld_reference.py` (`TiltedClubOnHub`) is the independently derived Newton-Euler reference for the ZTCF/ZVCF hand-on-club split (#15685). Test-only software reference, not a golfer or club model.

## Tool Contract

`src/shared/python/tool_contract/` (#17271) is the one Qt-free, versioned description of a tool that schema-driven tool pages render: inputs as JSON Schema, `UiHints` (groups and field controls) and `ResultHint` viewers. Inconsistent contracts raise `ValueError` naming the tool or field. `ordered_fields` gives the render order, with inputs that have no hint last; `validate_against_manifest` rejects a `tool_id` that is not a launcher tile. `schemas/tool-contract-v1.json` is generated and byte-checked; regenerate it with `python3 -c "from src.shared.python.tool_contract import render_tool_contract_schema as r; print(r(), end='')" > schemas/tool-contract-v1.json`.
