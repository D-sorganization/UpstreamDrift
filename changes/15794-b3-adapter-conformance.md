---
issue: 15794
summary: "Add the B3 five-engine adapter conformance gate against the pinned A1 fixture and registered tolerances"
dl_state: "in_review"
next_step: "Merge, then feed real Drake/Pinocchio/OpenSim/MyoSuite/Simscape adapter evidence through the gate on fleet runners."
branch: "claude/15794-b3-adapter-conformance"
---

Added `src/config/parity_adapter_conformance.py`: `ConformanceEvidence`, `evaluate_adapter_conformance`, `unavailable_verdict`, and `verified_cell`. Evidence from Drake, Pinocchio, OpenSim, MyoSuite, or Simscape conforms only when its fixture id equals the one derived from the committed A1 pin, every bound registered for the matrix's tolerance regime is present, finite, non-negative, and within budget, and engine provenance holds (Pinocchio external solver for constrained contact; Simscape offline golden digest bound to the same fixture id and model hash, with beam discretization for flexible shafts). Missing engines are recorded as failing verdicts, never skipped. Tests: `tests/unit/config/test_parity_adapter_conformance_b3.py`.
