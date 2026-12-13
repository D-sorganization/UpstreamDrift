---
issue: 16605
summary: "Resolve RScapInputX to one elevation-positive sense across the sign map, wrist/scapula ROM label, range header, address norms and HRG table; add a four-file parity test and a compiled-model FK direction check."
dl_state: "in_review"
next_step: "Run fleet gates on the PR; the R scapula range magnitude (-35..20 vs L -20..35) remains a separate ROM characterisation question."
branch: "fix/16605-rscap-sign-authority"
paths: "src/shared/python/motion_matching/wrist_scapula_rom.py,src/shared/python/motion_matching/range_of_motion.py,src/config/golf_address_joint_norms.json,tests/unit/motion_matching/test_issue_16605_rscap_sign_parity.py,docs/research/human_realistic_golfer/human_realistic_golfer.tex"
---
