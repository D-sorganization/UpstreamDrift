---
issue: 13757
summary: "Record Iron Regeneration Blocker and Preserve Fitted Historical Replay"
---

PR #18515 on dwight-cx-grip13757b/iron7. Current-base nominal iron regeneration fails the unchanged legal-tee contract (+104.4 mm > 101.6 mm); old receipts are preserved and provenance remains blocked. The B speed pin and every limit remain unchanged. Follow-up #18555 remains open; independent exact-head review is required before arming.

The static-seed/ZMP attempt is retained separately in `anthro_iron_seeds_zmp_grip13757`; its source chain validates, but physical acceptance is REJECTED (3000.58 mm whole-marker RMS against the unchanged 95 mm gate). The nominal attempt emits no receipt, leaving two provenance tests blocked. The regeneration record includes exact source/runtime/model hashes. No arming; qualification remains with #18555.
