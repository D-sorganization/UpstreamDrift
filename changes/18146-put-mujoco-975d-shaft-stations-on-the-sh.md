---
issue: 18146
summary: "Put MuJoCo 975D shaft stations on the shaft line"
---

The `club-975d` shaft stations were placed in spec-body coordinates without the
body-to-element transform. Only the 975D export changes. Results computed with
the earlier compiled 975D model used the misplaced shaft mass; re-run any that
are relied on. Other engine parity work under #18146 stays open.
