---
issue: 17953
summary: "Map full-body MuJoCo state and effort by joint name, reject root and shaft commands, and check passive shaft convergence at 0.25 and 0.125 ms."
branch: "codex/17953-named-plant"
---

Run the named plant and shaft checks before building controllers. The grip-clamped release measures integration error only.
