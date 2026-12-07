---
issue: 15275
summary: "PR 16335 added the wrist event marker module without an inventory row, leaving divergence_inventory --check stale on main; shard the entry and pin it per path."
title: "Register the Wrist Event Marker Path in the Divergence Inventory"
branch: "qwen/rm3193-p0-divergence-inventory"
paths: "docs/shared_tools/divergence_inventory.d/anatomical_angles_swing_wrist_event_markers.py-20d2a276d30f.json, tests/unit/scripts/test_divergence_inventory.py"
---

Branch: qwen/rm3193-p0-divergence-inventory. Validation: divergence_inventory --check exits 0; tests/unit/scripts/test_divergence_inventory.py (44 cases) and test_post_merge_divergence_inventory.py green. Blockers: none. Next step: independent exact-head review by a non-Qwen provider.
