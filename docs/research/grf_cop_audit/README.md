# Vertical GRF and CoP Audit

**Virtual plates only.** `driver_v2_bundle.npz` records simulated driver states. The same contact law evaluates the feedback reference (plate) and target poses with finite-difference rates (model). No hardware validation.

Run `python -m scripts.audit_grf_cop` with MuJoCo from the repository root. See [input and methods](methods.md) for paired recordings.

[CSV](audit.csv) at stride 150. Statistics use every frame.
Residuals are model minus plate. Blank CoP means no valid contact.
Raw columns precede stance-filtered values (dual-pass Butterworth, 18 Hz target).
Each foot uses its own contact intervals. Totals sum wrenches before division.

| Support | Frames | Paired CoP | Fz RMS Error (N) | Planar CoP RMS Error (mm) |
| --- | ---: | ---: | ---: | ---: |
| left | 1651 | 1499 | 152.681 | 33.311 |
| right | 1651 | 1425 | 144.867 | 28.483 |
| total | 1651 | 1596 | 152.429 | 82.616 |
