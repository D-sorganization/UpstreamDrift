## MAP Hip Joint Calibration

[MAP Hip Joint Calibration](../../../src/shared/python/motion_pipeline/scaling/map_hjc_calibration.py) (WP2 #17967)
- Supply the trusted WP1 digest, positive measured and template lengths (m), local marker offsets (m), and rigid pelvis-frame femur samples (m). Scale = measured/template. Offsets and lengths are inputs.
- Below 20° trimmed max pairwise span (80% of rays closest to the median ray, checked from the prior center and on post-fit inliers) or when fewer than `min_frames` inliers remain post-fit, retain its mean and multiply covariance by 1.05. Span alone cannot guarantee full excitation.
- Otherwise minimize Gaussian center prior cost plus Huber radial errors (10 mm cutoff, 4 mm noise) over center and radius. IRLS stops below a 0.1 µm step within 25 updates. Report the center block of inverse weighted information (m²).
- Run `python -O -m pytest --disable-socket tests/unit/motion_pipeline/test_map_hjc_calibration.py`. Seed 17967 requires error below 5 mm and squared Mahalanobis distance ≤16.27. Seed 777 requires below 6 mm with 15% outliers. Synthetic evidence only.
