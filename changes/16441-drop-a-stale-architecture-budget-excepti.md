---
issue: 16441
summary: "Drop a stale architecture budget exception (validate_inertia_tensor is back at the 100-line budget) and add a full-scan guard so an exception that no longer suppresses a violation can never silently re-permit a future regression"
---
