---
issue: 17197
summary: "pin the flex sweep's lead-in sensitivity on the reference arc and publish the tested allowance"
---

# Lead-In Sensitivity of a Stiffness Comparison Is Now Tested

`flex_sweep.LEAD_IN_ALLOWANCE_MPS` (0.035 m/s) is the stated tolerance for how
much the reference-arc club-speed change (stiffness scale 1.0 to 0.8) may vary
across lead-in times from 0.20 s to 0.45 s. The start-state disclosure prints it,
and `tests/unit/club_fitting/test_lead_in_sensitivity_17197.py` holds every
lead-in time to one band of that width with one sign (measured spread
0.0304 m/s; 0.152 m/s with a sign change for a start at rest). The simulation
itself is unchanged.
