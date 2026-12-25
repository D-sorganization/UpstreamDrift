---
issue: 17068
summary: "Candidate-session ingestion reads the acceptance engine's is_physically_accepted flag, so a REJECTED receipt is no longer ingested as accepted"
next_step: "Apply the remaining sibling verdict fix UD-G-01 (the kinetic-match verdict never reads the allocation's success) in its own PR"
branch: "lane/e2e-17068"
paths: "src/shared/python/motion_matching/candidate_session.py,src/api/routes/capabilities.py,tests/unit/motion_matching/test_candidate_session.py,tests/unit/api/test_candidate_session_routes.py"
---
