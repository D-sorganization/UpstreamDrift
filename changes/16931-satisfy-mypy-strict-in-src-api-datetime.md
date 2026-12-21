---
issue: 16931
summary: "Satisfy mypy --strict in src/api datetime compat and the recording service, retiring the baselined savez_compressed arg-type error and tightening the src/api ratchet budget 1 -> 0."
dl_state: "in_review"
next_step: "Await CI on PR"
title: "Satisfy MyPy Strict Checks in API Datetime Compat and Recording Service"
branch: "lane-ud-api-mypy-strict"
paths: "src/api/utils/datetime_compat.py,src/api/services/recording_service.py,scripts/config/full_src_mypy_baseline.json,scripts/config/mypy_error_count_ratchet.json"
---
