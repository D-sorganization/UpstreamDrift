# Golfer Scratch Digest

Create a complete scratch export on a clean checkout that matches freshly
fetched `origin/main`:

```bash
python scripts/prepare_golfer_delivery.py --scratch --repo "$PWD" \
  --output /tmp/golfer-delivery-review
python scripts/golfer_reviewed_digest.py --repo "$PWD" \
  --scratch-export /tmp/golfer-delivery-review
```

The export defaults to all twelve golfers and verifies both modes in a
temporary library. Digesting is read-only for the scratch export and libraries,
but updates fetched Git metadata and may create Python caches. It rejects stale
checkouts, incomplete rosters, missing bindings, and manifests from another
commit. Its SHA-256 binds exact catalog and manifest bytes, canonical profiles,
and every file in the scratch tree. It supports reproducibility, not likeness.

The manifest records the optional temporary-library verification explicitly:
`library_import` is `verified` when the #15957 importer ran and `not_run` under
`--skip-library-import`, and every variant carries a matching
`import.status`. The `MUJOCO_GL` default is `egl` on Linux and `glfw`
elsewhere, because MuJoCo rejects `egl` off-Linux; a preset environment value
always wins.

The determinism regression runs two independent one-player exports for speed
and compares their complete digest input records. Those partial exports are
not eligible for the twelve-player digest command.

The scratch-root ownership precondition applies only where the platform models
POSIX ownership. Windows synthesises `st_mode` from the DOS read-only attribute,
so a directory always reports `0o777` and `Path.chmod` cannot narrow it; a
mode-bit test there rejects every Windows export without protecting anything.
On Windows the digest still binds the tree through the regular-file reads and
the inventory hashes while the operator keeps the scratch directory private; on
POSIX a foreign-owned or group/world-writable root is still rejected.
