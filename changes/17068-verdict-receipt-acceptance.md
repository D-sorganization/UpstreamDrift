---
issue: 17068
summary: "Motion Matching tool verdict reads the receipt's own acceptance block, so a REJECTED receipt can no longer report PASSED"
next_step: "Apply the sibling verdict fixes UD-G-03 (candidate ingestion default) and UD-G-01 (kinetic allocation success) in their own PRs"
branch: "fix/17068-verdict-receipt-regression"
paths: "src/tools/motion_matching/pipeline.py,src/tools/motion_matching/gui.py,src/shared/python/motion_matching/acceptance.py,tests/tools/motion_matching/test_pipeline.py,tests/tools/motion_matching/test_motion_matching_gui.py,tests/unit/motion_matching/test_pink_pipeline_receipts.py"
---
