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

## Catalog Contract Harness

`prepare_golfer_delivery.py` validates each selected catalog entry before it
exports a model. The checks live in
`src/shared/python/model_appearance/player_catalog_validation.py` and cover the
twelve-player roster from the golfer-expansion epic:

- every player has a display name, finite positive stature and mass, at least
  one public `https` source with stated values and era, and an explicit
  uncertainty note;
- the appearance validates against the shared schema and material library, and
  appearance names stay unique across the catalog;
- a `height_mass` frame prior requires a source that actually states a mass,
  and an unsourced mass must be documented as an estimate instead of being
  presented as a measurement. Moe Norman's unmeasured mass therefore keeps a
  null prior.

`validate_catalog()` checks the shipped catalog, and `validate_roster()` reports
any missing epic player. The harness validates evidence and intent only: it
asserts no likeness and certifies no measured anatomy.

## Portable Delivery Bundle

Package a verified export into a single distributable archive that carries
the per-player source attribution, the asset license provenance and its own
integrity index:

```bash
python scripts/package_golfer_delivery.py --repo "$PWD" \
  --source /tmp/golfer-delivery-review --output /tmp/golfer-delivery.zip
python scripts/package_golfer_delivery.py --verify /tmp/golfer-delivery.zip
```

`build` refuses an export whose `SHA256SUMS` or `delivery-manifest.sha256`
does not match the bytes on disk, whose roster or per-mode binding receipts
are incomplete, whose `library_import` is not `verified`, or whose
`final_candidate` status lacks the operator-reviewed digest. The archive
keeps the established `sized/<player>/` and `reference-skins/<player>/`
layout, embeds `manifest.json` (schema `golfer-delivery-bundle/1`),
`delivery-verification.json` and an attribution `README.md`, and is
byte-deterministic for one verified input tree. `verify` re-checks the
archive stand-alone, without the export directory: it cross-binds the
bundle index to the embedded delivery manifest and verification document,
requires every core model file and native preview receipt, and re-checks
the recorded sized stature/mass, three-state dynamics and rendered-height
evidence, so re-sealing the bundle index alone cannot validate a tampered
model.

Both commands also require every packaged `model.xml` to reproduce the
`sha256:<digest>` native binding hash that the library import recorded for
that variant. That hash is the identity the desktop tool recomputes from the
bound XML before it admits a model to a swing fit, and it is the only piece of
delivery evidence that is not re-derivable from the export tree, so an export
whose models were regenerated after the verified import is refused instead of
being packaged with a stale binding. The check proves the bundle ships the
model that was bound; it certifies no fitted swing.

The bundle transfers digests, not truth: a preliminary export stays marked
`PRELIMINARY`, media reuse rights stay unreviewed, and no bundle asserts a
likeness, a fitted historical motion or measured anatomy.
