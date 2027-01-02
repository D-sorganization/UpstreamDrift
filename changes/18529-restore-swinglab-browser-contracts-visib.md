---
issue: 18529
summary: "Restore SwingLab browser contracts, visible recorded overlays and fit provenance, non-destructive grip reset, and required CI browser execution."
---

## Browser Readiness

CI first-paint contention is excluded from interaction timing: await the startup screen and canvas resize, then measure playback with the page timer. All interaction deadlines and behavioral bounds remain unchanged. The five browser suites pass 29 cases without skips.
