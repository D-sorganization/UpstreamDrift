---
issue: 16453
summary: "actionlint bootstrap downloads into isolated temp dirs and atomically publishes a cached binary so parallel unit-gate workers cannot corrupt the shared download (merge-queue eviction of #16468)"
---
