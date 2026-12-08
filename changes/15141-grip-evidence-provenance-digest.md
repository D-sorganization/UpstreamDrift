---
issue: 15141
summary: "Bind the grip-hand evidence PNGs to the render receipt with SHA-256 digests and a recorded source commit, closing the provenance ask of the exact-head review finding 1."
dl_state: "in_review"
next_step: "Independent exact-head re-review of the repair head; human visual disposition remains with the owner."
branch: "cursor/grip-hand-render-mesh-fix-8498"
---

The exact-head review finding 1 required regenerating the after/acceptance
PNGs and receipt with recorded source provenance. The receipt now replays
against live geometry, but the PNG bytes themselves were unbound: swapping an
image for an older render kept the replay guard green. This change adds a
provenance block to render_stats_after.json (renderer script, source commit
64d12864a7499021139cdc8f329e75512a05b34c, SHA-256 for all sixteen
after/acceptance PNGs), makes render_grip_hand_evidence.py record the same
provenance on any future render, and adds a --stamp-provenance mode that binds
an existing receipt without re-rendering pixels. The guard test asserts the
committed image bytes hash to the recorded digests and that the receipt
declares a full-length source commit. No tolerance, limit or geometry
constant changes; the human visual sign-off gate (#15150 Quality Bar item 4)
is untouched and remains open.
