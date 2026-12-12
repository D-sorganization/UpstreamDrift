# UI Asset Governance

Every asset used by the presentation layer is listed in
[`manifest.json`](manifest.json) and governed by
[`tools/assets/fetch.py`](../../tools/assets/fetch.py) (WP-3 of epic
#15829). MuJoCo stays authoritative for physics; nothing here feeds back
into simulation.

## Manifest Rules

- Licence: SPDX `CC0-1.0` or `MIT` only. No proprietary likenesses.
- `source_url`: an HTTPS URL for the pinned upstream file.
- `sha256`: 64 lowercase hex characters, verified before any fetched
  bytes are written to disk.
- `size_bytes`: the exact byte size of the pinned file.
- `storage`: `git` for small light files only (at most 512 KB each);
  `external` for heavy assets.

## What Stays Out of Git

Weighted glTFs (`.glb`, `.gltf`), HDRIs (`.hdr`, `.hdri`), Blender files
(`.blend`), and KTX2 textures are heavy. They are published as
hash-pinned release artifacts outside Git and fetched on demand:

```powershell
python tools/assets/fetch.py fetch --manifest ui/assets/manifest.json --id <asset-id> --dest <outside-git-dir>
```

Fetch into a directory outside the repository (or a git-ignored cache).
The 512 KB guard still flags oversized files left under `ui/assets/`.

## Checks

```powershell
python tools/assets/fetch.py verify --manifest ui/assets/manifest.json
python tools/assets/fetch.py check-size --root ui/assets
```

`verify` fails closed on unknown schema versions, duplicate ids,
non-CC0/MIT licences, non-HTTPS sources, malformed SHA-256 values,
non-positive sizes, paths escaping this directory, and heavy assets
marked for Git storage. `check-size` is the pre-commit guard: it exits
non-zero when any file under `ui/assets/` exceeds 512 KB.

## Blender Isolation

Blender (`bpy`) is never imported by this tool or the UI. The optional
4K cinematic export path (WP-11) keeps `bpy` imports isolated under
`tools/blender/` and consumes the same versioned recordings as the
browser viewer.
