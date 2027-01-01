---
issue: 18409
summary: "Reject mixed fit club or golfer models and unverified package receipts"
---

Receipt checks now reject missing, null, blank and non-string identities,
wrong-part receipts, non-object JSON and unreadable JSON before comparing parts.
Synthetic regression tests cover each rejection and the CLI failure status.
This validates receipt labels only; it does not certify rendered outputs,
digest integrity, physical behavior or owner approval for package promotion.

PR #18420 remains subject to an independent review of the pushed head.
