# Divergence Inventory Fragments

Per-entry overlays for `../divergence_inventory.v2.jsonl`, added by UD #16065 so
two pull requests never edit the same inventory line. The committed artifact is
this directory merged over the base JSONL, and `--check` validates that view.

## Adding a Fragment

Feature pull requests do not add a fragment and do not edit the base JSONL
(#16118). After merge, `divergence-inventory-artifact.yml` publishes the
current inventory outside the tree. A new file that only UpstreamDrift holds
needs no fragment: `--check` accepts it and `--shard` skips it. When `--check`
names a path that Tools also holds, or an entry already listed here, add the
fragment with `--shard`.

From the repository root, once the shared-code change is in the working tree:

```
python -m scripts.shared_tools.divergence_inventory --shard
```

`--shard` compares the trees with the committed view (base plus fragments) and
writes one file per entry that differs; it never rewrites the base JSONL.
Do not name or
copy a fragment by hand: the reader rejects a file whose name is not the
deterministic id of the entry it declares, and two fragments claiming one entry
are reported as a duplicate id.

## Fragment Format

One JSON object per file, named `<slug>-<digest>.json`, where `<slug>` is the
inventory path with every character outside `A-Za-z0-9._-` replaced by `_` and
`<digest>` is the first 12 hex digits of the SHA-256 of that path. An entry that
differs from the base carries its record -- the same four stable fields as a base
line, with `record["path"]` equal to the fragment's own `path`:

```
{"schema_version": 2, "path": "ai/gui/panel.py", "record": {"path": "ai/gui/panel.py",
 "classification": "diverged", "package": "ai", "spelling_only": false}}
```

An entry the base still lists but the trees no longer hold carries a tombstone:

```
{"schema_version": 2, "path": "ai/gui/panel.py", "removed": true}
```

Keep one line, LF endings, and a `schema_version` matching the base header.

## Compaction

`--write` regenerates the base from the trees and deletes the fragments it now
covers, so this directory stays a short-lived overlay, not a second source of
truth. Run it once fragments have accumulated or the `vendor/ud-tools` pin moves.
