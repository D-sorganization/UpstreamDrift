---
issue: 16850
summary: "Wire Simple Record/Stop to the real recorder, gate Review on a finalized playable session, persist plan_id with the capture-time calibration verdict, and route resume and step navigation through that record, refusing a Step 2 camera the saved session never had; the take rules now live in simple_take.py and the step-details dock in workflow_panel.py so the tile stays inside the file-size budget"
branch: "worktree-ud-16850-capture-plan-resolver"
paths: "src/tools/capture_rig/gui.py src/tools/capture_rig/journey_actions.py src/tools/capture_rig/simple_panel.py src/tools/capture_rig/simple_steps.py src/tools/capture_rig/simple_take.py src/tools/capture_rig/workflow_panel.py docs/development/monolith_refactor_register.md tests/tools/capture_rig/test_simple_panel.py tests/tools/capture_rig/test_simple_steps.py"
---
