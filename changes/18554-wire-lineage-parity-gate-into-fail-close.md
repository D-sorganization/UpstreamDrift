---
issue: 18554
summary: "Add lineage parity admission API only, with no production caller"
---

API only, with no production caller. This PR adds `admit_engine_fit_submission` as a fail-closed admission API; it does not wire the gate into any production path. Wiring a real fit-acceptance step remains open on #18554.
