---
issue: 16455
summary: "Flare router fails closed (422) when heat release or radiation-zone outputs are non-finite, instead of returning 200 with JSON nulls."
dl_state: "in_review"
next_step: "Merge after CI; paired with the Tools guard from Tools#6206."
owner: "qwen"
branch: "fix/6206-flare-nonfinite"
paths: "src/shared/python/calc_backend/routers/flare.py,src/shared/python/calc_backend/tests/test_flare_nonfinite_6206.py"
---
