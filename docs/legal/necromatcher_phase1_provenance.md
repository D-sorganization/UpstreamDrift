# NecroMatcher Phase 1 Checkpoint Provenance

Issue: #16719 (panel `th_1bd45e9f27bd`). Verified 2026-12-15 before any artifact was wired into the pipeline.

The machine-readable record is `src/shared/python/model_appearance/face_match_provenance.json`, validated by `model_appearance/face_provenance.py`, which rejects missing or duplicate artifacts, unverified entries, non-commercial or copyleft licences, unpinned checkpoints and omitted restricted-model exclusions.

## Verified Artifacts

| Artifact | Licence | Pin | Evidence |
| --- | --- | --- | --- |
| MediaPipe Face Landmarker (`face_landmarker.task`, float16/1) | Apache-2.0 | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` | MediaPipe repository `LICENSE` |
| OpenCV Zoo SFace (`face_recognition_sface_2021dec.onnx`) | Apache-2.0 | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | OpenCV Zoo SFace `LICENSE` |
| MPFB2/MakeHuman basis (base mesh, targets, rigs, poses) | CC0-1.0 | Assets only; GPL-3.0 code excluded | MPFB2 `LICENSE.md` sections C and D |

## Exclusions and Out-of-Process Boundary

MICA, DECA, EMOCA, SMIRK, HRN, NextFace, 3DDFA-V3, BFM, `nvdiffrast` and restricted ArcFace checkpoints are excluded. MPFB2 code is GPL-3.0 and is never imported, vendored or linked into UpstreamDrift: the CC0 asset basis is transferred once by an out-of-process headless Blender invocation, and `face_provenance.copyleft_imports` scans `src/` for direct `bpy`, `mpfb` and `makehuman` imports in the unit suite.
