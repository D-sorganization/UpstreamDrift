# Fleet Render Presets

The fleet-render CLI checks [registry.json](registry.json) before probing a backend.
It passes the registered script path to the host adapter. An unknown, disabled or
malformed preset yields an `input_schema` receipt and exit code 2. The registry
does not execute scripts. Registration binds inputs to their expected hashes.
Each output still needs its own measured QC evidence.

## Package Preset 07

The canonical `preset_07_tension_compression` uses the existing
[Showcase 07 descriptor](../../../shared/python/showcase/presets/preset_07_tension_compression.json)
and the Parkland Fairway plate. Its input manifest reference identifies the
descriptor bytes. Its output filename is `07_Tension_and_Compression_Shading.mp4`.

Record comparable timings using `record_sec_per_frame_benchmark` from
`showcase.preset_07_registry`. Supply both seconds per frame values from
the same measurement procedure and name the previous preset 06 in the package.
Pass the resulting record to `fleet_render.showcase_regenerator.preset_07_entry`
and include the returned entry among the nine canonical inputs to
`regenerate_showcase_package`. For run `default` and view `FO_DTL`, the host receives
the validated plan, script path and plate on the entry. It must return
`staging_dir / entry.plan.output_relpath` containing the composite face-on and
down-the-line file. Inspect `manifest.preset_07` for the benchmark and the hashes
of the descriptor, script and plate. A synthetic timing fixture can verify this
contract but cannot establish production throughput.

## Package Preset 10

Use `fleet_render.preset10_registry.discover_preset10()` to resolve the
[registered layout](preset_10.json) for `10_ZTCF_ZVCF_Hand_Forces`. It checks
the planner, descriptor and Parkland Fairway geometry against the catalog.
The planner describes the six panels. The host supplies the Blender 5.1.0
execution script and synchronous runner.

Use `showcase.preset10_ztcf_zvcf.select_render_frames` for the frame selection.
Call `fleet_render.preset10_package.preset10_entry` with this selection,
`regenerator_script` and `runner`. Add the result to the original nine entries
and its ID to `canonical_ids` for `regenerate_showcase_package`. Pass those
same ten IDs to `verify_showcase_manifest` as `expected_canonical_ids`.
Keep comparison IDs separate.

The runner must write the video and all requested 3840 × 2160 PNGs relative
to the supplied staging manifest. The package records their paths and hashes
along with the manifest under `preset10/`. A failed render leaves the previous
package in place. Output hashes and PNG headers alone cannot certify visual
quality or geometric accuracy.

## Register a Preset

Run this command at the project root to generate the structural JSON Schema
from the CLI's validation model.

```bash
python3 - <<'PYTHON'
import json
from src.shared.python.fleet_render.preset_registry import RegistryManifest

print(json.dumps(RegistryManifest.model_json_schema(), indent=2))
PYTHON
```

Use `load_registry` for the additional checks across records and on disk.

Use `schema_version` of `fleet-render-presets/1` and a `presets` array. Each
entry identifies a unique `preset_id`, a `family`, a repository-relative
`script_path` to an existing Python file, an `owner`, a tracking `issue` number
or null, known `quirks` and a `qc_profile`.
Set `successor` to a runnable preset ID or null.

Each family can have one `canonical` default. A `verified` alternative can also
run by ID. Keep `glitchy` and `deprecated` entries for diagnostics. For runnable
entries, pin `dependency_locks` and `asset_locks` by name to lowercase SHA-256
digests and give the package `receipt_ref` a relative `path` and `sha256`.
The registry checks the reference format. Package verification checks the bytes.

For multiple simulations, supply a `runs` array with distinct `run_id` values
and per-run `overrides`. All runs share the preset's package receipt. See the
[synthetic catalog and dispatch tests](../../../../tests/unit/fleet_render/test_cli_and_adapters.py)
for a five-run example including a rigid twin.

## Check Legacy Coverage

Call `load_registry(root, legacy_baseline=baseline)` with a trusted frozen set of
`(preset_id, script_path)` pairs from the previous inventory. A legacy `work_*`
script can remain only as `glitchy` with `reason` set to `unverified`. Entries
may be removed. Never derive the baseline from the proposed catalog. Call
`registry.require_entrypoints(paths)` with the independently discovered script
paths to catch omissions. Use `registry.resolve(preset_id)` to select a runnable
entry. A host with a legacy inventory must supply the same `legacy_baseline`
when calling `cli.main`. Command-line arguments cannot expand that inventory.

## Check Render Evidence

Hosts pass `qc_profiles` keyed by the registered QC profile name and a dedicated
`receipt_dir` to `fleet_render.cli.main`. Each profile supplies an expected
`frame_count`, named `keyframes`, `ball_tolerance_m` and `shaft_tolerance_m`.
The registry supplies the preset identity, status and locks. The renderer returns
a `RenderResult` with independent `measurements`, including the full commit,
run ID, preset ID, QC profile, observed locks, frame count, keyframes and a
`qc_visual` boolean. See the [adapter test](../../../../tests/unit/fleet_render/test_cli_and_adapters.py)
for the host contract.

A measurement at each keyframe contains the 3D ball position and signed shaft
deflection in metres. The gate checks Euclidean position error and absolute
deflection error. Equality at either tolerance passes. Missing or extra frames,
unverified geometry and quarantine block artifact publication with exit 5.
Stale locks block with exit 3. A visual warning alone allows publication.
The detailed `<preset_id>.json` records expected and measured values atomically.
The CLI still writes its compact execution receipt to stdout.

## Replay the Pinned Smoke

Run the standard-library synthetic probe from the repository root.

```bash
python3 -m scripts.render_preset_smoke ./smoke-state "$(git rev-parse HEAD)"
```

The [nightly workflow](../../../../.github/workflows/render-preset-smoke.yml) runs on
the fleet at 04:17 UTC. It checks the pinned profile digest, rasterizes two
independent sequences at 1 mm per pixel and records both attempts. Only a
repeated failure of the same measurement on the same revision and locked profile
can demote the effective status to `glitchy`. The catalog stays read-only.

The receipt carries the original seven-day deadline. Rechecks cannot extend
or cancel it. Expiry blocks the smoke until a maintainer resolves the underlying
problem and reviews the quarantine. The workflow restores the last receipt from
the Actions cache and retains run artifacts for 14 days. Cache eviction loses
that history, so recover the last receipt from the artifact before resuming
a quarantined lane. The synthetic profile tests the QC path and does not
certify production frames.
