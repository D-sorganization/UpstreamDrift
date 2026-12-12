---
issue: 16539
summary: "Add parameterized assembled-model CI tests (9a mass/inertia, 9b basis/scapula, 9c clubhead manifest normalization)"
dl_state: "in_review"
next_step: "Independent review and CI; do not self-arm from the author session."
branch: "muse/16539-assembled-model-ci"
paths: "tests/unit/engines/test_assembled_model_ci_16539.py,assets/club_heads/provenance.json,scripts/generate_club_head_assets.py,scripts/build_driver_head_460cc.py"
---

Parameterized assembled-model CI gates: 9a pins the 77.6 kg bare human plus the one 0.35 kg club across the YAML/MJCF/URDF variants with positive-definite segment inertia; 9b pins right-handed world bases (det == +1) and upward bilateral scapula elevation; 9c normalizes every clubhead manifest family to metres and the shared head frame while preserving the driver-head-460cc.xml hold. Panels th_de13fbba393c / th_c2302e12ade2.
