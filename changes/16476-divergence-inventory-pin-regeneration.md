---
issue: 16476
summary: "Keep a regression test pinning the committed divergence-inventory header's tools_pin to the vendor/ud-tools gitlink, so a pin bump without regeneration fails the unit gate; the v2 regeneration and shard compaction themselves shipped in #16481."
branch: "qwen/16476-divergence-inventory-fix"
paths: "tests/unit/scripts/test_divergence_inventory.py"
---
