---
issue: 17543
summary: "NeuralMotionRunner.prepare now rejects bool for the int hyperparameters epochs and batch_size; previously isinstance(True, int) admitted epochs=True and silently trained a single epoch (#17543)."
dl_state: "in_review"
next_step: "Independent exact-head review by a non-Qwen lane; then arm via safe_arm_pr.py."
branch: "feat/upstreamdrift-17543-live"
paths: "src/shared/python/training/runtime/adapters/neural_motion.py,tests/unit/training/test_neural_motion_runner_nm11.py"
---

Branch feat/upstreamdrift-17543-live. TDD: added 5 guard tests to tests/unit/training/test_neural_motion_runner_nm11.py (2 red before the fix), then folded the two identical int checks into one loop that mirrors TrainingConfig.\_validate_optional_caps. Validated: pytest 13 passed, ruff check + format --check clean, mypy clean on the adapter, code_quality_check rc 0. Residual left open deliberately: lr=True still passes the float guard in prepare, and PyTorchCVAERunner.prepare validates no hyperparameters at all - both are outside the int-hyperparameter scope of #17543.
