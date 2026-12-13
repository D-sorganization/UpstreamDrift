---
issue: 16387
summary: "Validate iron and wedge clubhead geometric parameter bounds"
paths: "src/shared/python/model_appearance/blade_head_bounds.py,tests/unit/model_appearance/test_blade_head_bounds.py"
---

Branch feat/16387-iron-wedge-bounds: adds an inclusive parameter envelope (mass, loft, lie, sole width) for iron and wedge heads with require/ensure contracts; 50 unit tests pass, ruff and mypy clean. Driver 460cc canonical XML untouched.
