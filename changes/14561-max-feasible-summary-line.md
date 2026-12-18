---
issue: 14561
summary: "SHOW-C5: the speed-continuation report gains one 'Max feasible:' line. It says the top target was reached, or names the reached speed as a checkpoint below the target, the stop rung (the first rejected rung above the reached speed) and every torque and kinematic binding on it, or says no binding was named. render_continuation_report's preconditions now raise PreconditionError in the body, so they also hold under python -O."
branch: "claude/14561-max-feasible-summary"
paths: "src/shared/python/impact_optimization/continuation_report.py,tests/unit/impact_optimization/test_continuation_max_feasible_14561.py"
---
