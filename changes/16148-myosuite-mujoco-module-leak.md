---
issue: 16148
summary: "test_myosuite_engine installs its fake mujoco with patch.dict so the real module is restored instead of popped, and an autouse guard fails any test there that leaves sys.modules mujoco changed; this removes the root cause of the order-dependent #16133/#16145 worker-test failures."
---
