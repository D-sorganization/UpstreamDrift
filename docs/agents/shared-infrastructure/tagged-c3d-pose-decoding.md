## Tagged C3D Pose Decoding

[Tagged C3D Pose Decoding](../../../src/shared/python/motion_pipeline/transforms/__init__.py)
uses `decode_triads(C3DAdapter().load_tagged(path))` with ezc3d. UD v1 stores
local X and Y columns as 100 mm offsets in Z-up coordinates. The normalized
Gram matrix must match identity within 1e-4 before cross-product recovery.
[RW3 Export](../../../src/shared/python/motion_pipeline/sinks/rw3_sink.py)
requires complete, evenly sampled poses. Pass the C3D source path to
`write_any` to retain earlier calibration losses in the receipt.
