# Fleet Render Presets

The fleet-render CLI checks [registry.json](registry.json) before probing a backend.
It passes the registered script path to the host adapter. An unknown, disabled or
malformed preset yields an `input_schema` receipt and exit code 2. The registry
does not execute scripts. The initial catalog is empty because showcase layout
descriptors alone cannot establish script provenance or a successful QC run.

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
