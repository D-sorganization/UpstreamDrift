# UI Asset Governance

Every presentation-layer asset is listed in [`manifest.json`](manifest.json) and
governed by [`tools/assets/fetch.py`](../../tools/assets/fetch.py) (WP-3 of epic
#15829). MuJoCo stays authoritative for physics; nothing here feeds back into
simulation.

## Manifest Rules

- Licence: SPDX `CC0-1.0` or `MIT` only. No proprietary likenesses.
- `source_url`: an HTTPS URL for the pinned upstream file.
- `sha256`: 64 lowercase hex characters, verified before any fetched bytes are
  written to disk.
- `size_bytes`: the exact byte size of the pinned file.
- `storage`: `git` for small light files only (at most 512 KB each); `external`
  for heavy assets.

## What Stays Out of Git

Weighted glTFs (`.glb`, `.gltf`), HDRIs (`.hdr`, `.hdri`), Blender files
(`.blend`), and KTX2 textures are heavy: they are published as hash-pinned
release artifacts outside Git and fetched on demand into a directory outside
the repository (or a git-ignored cache):

```powershell
python tools/assets/fetch.py fetch --manifest ui/assets/manifest.json --id <asset-id> --dest <outside-git-dir>
```

## Checks

`check-size` is the pre-commit guard; `verify` validates the manifest:

```powershell
python tools/assets/fetch.py verify --manifest ui/assets/manifest.json
python tools/assets/fetch.py check-size --root ui/assets
```

`verify` fails closed on unknown schema versions, duplicate ids, non-CC0/MIT
licences, non-HTTPS sources, malformed SHA-256 values, non-positive sizes, paths
escaping this directory, and heavy assets marked for Git storage. `check-size`
exits non-zero when any file under `ui/assets/` exceeds 512 KB.

## Blender Isolation

Blender (`bpy`) is never imported by this tool or the UI. The optional 4K
cinematic export path (WP-11) keeps `bpy` imports isolated under `tools/blender/`.

The pre-commit manifest check also runs on deletions. Every file except
`manifest.json` and this top-level `README.md` must match exactly one
`git` entry by relative POSIX path, size and digest. Symlinks, case collisions
and local copies of external assets fail verification. An empty list is
valid while all lighting and surface data are generated at runtime.
