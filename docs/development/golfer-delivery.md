# Golfer Scratch Digest

Create a complete scratch export on a clean checkout that matches freshly
fetched `origin/main`:

```bash
python scripts/prepare_golfer_delivery.py --scratch --repo "$PWD" \
  --output /tmp/golfer-delivery-review
python scripts/golfer_reviewed_digest.py --repo "$PWD" \
  --scratch-export /tmp/golfer-delivery-review
```

The export command uses the complete twelve-player catalog by default and
verifies both candidate modes in a temporary library. The digest command is
non-interactive; it refreshes `origin/main` metadata and does not write to the
scratch export or any library. It rejects stale or dirty checkouts, incomplete
rosters, missing modes or bindings, and scratch manifests from another commit.
Its SHA-256 binds the exact catalog file bytes, canonical per-player profiles,
and raw appearance, visual, receipt and model XML bytes for both modes. A
changed source or bundle requires a new scratch export and digest. The digest
supports review reproducibility; it does not establish historical likeness.

The determinism regression runs two independent one-player exports for speed
and compares their complete digest input records. Those partial exports are
not eligible for the twelve-player digest command.
