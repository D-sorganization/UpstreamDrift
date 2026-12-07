---
issue: 16378
summary: "Gate the committed v2 divergence inventory on main: the post-merge publication workflow now runs the committed-state check (base plus overlays) as a blocking step, so a shared path landed without a shard fails the same push instead of surfacing only in a manual audit (RM #3193 Phase 0)."
dl_state: "in_review"
next_step: "Independent exact-head review; arm only after the Divergence Inventory Artifact run is green."
title: "Divergence Inventory Main-Tier Gate"
branch: "fix/ci-divergence-inventory-main-gate-16378"
paths: ".github/workflows/divergence-inventory-artifact.yml,tests/unit/scripts/test_post_merge_divergence_inventory.py,.github/WORKFLOWS.md,docs/shared_tools/README.md"
---
