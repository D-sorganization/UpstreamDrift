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

The determinism regression runs two independent one-player exports for speed
and compares their complete digest input records. Those partial exports are
not eligible for the twelve-player digest command.
