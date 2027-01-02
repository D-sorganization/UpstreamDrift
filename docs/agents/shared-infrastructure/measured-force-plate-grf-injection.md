## Measured Force-Plate GRF Injection

`motion_matching.measured_grf_injection` provides the exclusive `GRFSource` enum,
SE(3) dual-plate wrench transform, strict in-window linear resampling of the world
wrench (never of CoP and force separately), and canonical SHA-256 provenance
verification covering the total and per-foot wrenches for KKT RHS assembly (#18081).
Masked numeric entries and non-real NumPy scalars raise `GRFPayloadError`; fill or
drop missing samples before injection. Roles, plate IDs, frame and units must be
plain nonblank `str` values (not `str` enums or NumPy strings), and the verifier
rejects metadata of any other type.

[Measured Force-Plate GRF Injection](../../../src/shared/python/motion_matching/measured_grf_injection.py)
