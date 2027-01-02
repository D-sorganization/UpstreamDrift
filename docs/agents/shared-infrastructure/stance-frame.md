### Stance Frame

`src/shared/python/biomechanics/stance_frame.py` fixes X left to right foot, Y to
the toes and Z up at one sample, and refuses swapped feet, wrong units and a
wrong up axis. Project points with `StanceFrame.project` instead of building
another basis. `tests/fixtures/motion_matching/stance_frame_cases.json` states
the expected answers for the Python and TypeScript versions.
