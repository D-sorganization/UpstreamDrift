# Shared Infrastructure Directory (Part 3/3)

Part of the [Shared Infrastructure Directory](../shared-infrastructure.md) index.

## AffineDrift Comparison Fixtures

`src/shared/python/affine_drift/` (#15800) owns the public AffineDrift replay data. `fixture_exporter.export_affinedrift_fixture` publishes two impact-aligned runs as the allowlisted `affinedrift-compare/v1` fixture (<300 KB, no simulation archive references) and `validate_affinedrift_fixture` gates it. `viewer_fixture.to_viewer_fixture` derives the `affinedrift_compare.v1` data the React `AffineDriftCompareViewer` reads from a validated export, so every time, angle, joint and event it draws is an exported value; labels and the trunk-angle channel come from `viewer_fixture_settings.json`. `validate_viewer_fixture` refuses everything the viewer's TypeScript parser throws on, and `write_viewer_fixture` writes the converted file under the same ceiling. Checks raise `FixtureSchemaError` (a `ValueError`) and survive `python -O`. Do not hand-author viewer fixtures or add a second converter.

## CI Runner Routing Evaluator

`scripts/ci/runner_routing.py` resolves a workflow job's `runs-on` value to the concrete runner label GitHub would pick, for the expression subset the CI routing uses (`!`, `&&`, `||`, `==`, `!=`, string literals, `github.event.repository.private`, `vars.CI_RUNNER_MODE`). Tests assert on the resolved label instead of on the expression text, so a green assertion states which runner a job actually gets; anything outside that subset raises `ExpressionError` rather than passing vacuously. The closed sets of opt-in-hosted, sensitive-local, owner-pinned and vendored jobs are named in `tests/ci/test_fleet_runner_routing_offload.py`. Hosted execution is an explicit `vars.CI_RUNNER_MODE == 'hosted'` opt-in; publication, incident-reporting, credentialed and owner-pinned jobs stay on the local fleet lane.
