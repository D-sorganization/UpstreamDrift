---
issue: 16719
summary: "Adds model_appearance/face_determinism.py: a cross-host determinism benchmark for the likeness QC gate that pins the SFace ONNX sha256 (from the provenance manifest), OpenCV build, 5-point alignment template digest and thread count, and fails closed on any pin mismatch, verdict disagreement or SFace-cosine/landmark-RMS spread past stated Phase 1 bounds."
next_step: "Measure the real cross-host spread on two fleet hosts once the OpenCV Zoo SFace and MediaPipe Face Landmarker adapters run (deferred validation); rigged jaw-open and neck-turn deformation checks."
title: "Cross-Host Determinism Benchmark for NecroMatcher Phase 1"
branch: "claude/adoring-curie-9jxwpm"
---
