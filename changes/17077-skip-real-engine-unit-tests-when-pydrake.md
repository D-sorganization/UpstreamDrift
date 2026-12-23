---
issue: 17077
summary: "Skip real-engine unit tests when pydrake or pinocchio is a mock, clearing 37 heavy engines-shard failures and errors"
---

`tests/unit/conftest.py` stubs an absent `pydrake` or `pinocchio` with a `MagicMock`, which `pytest.importorskip` accepts. The affected engines-shard tests now use `import_real_engine` and skip. They still run where the engine is installed.
