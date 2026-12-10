---
issue: 15522
summary: "Headless QTest E2E for the Golf Simulator console, plus disconnected-start and armed-prepare fixes"
---

The console previously rendered the CONNECTED badge before any connection, let
Prepare silently discard an armed shot, and returned Cancel to a stale IDLE
label. The new native offscreen QTest drives real clicks on the visible widgets
and pins those states, the shot lifecycle and the destination capability labels.
