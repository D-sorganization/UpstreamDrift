# Iron Head Inertia

`biomechanics.clubhead_inertia.with_mesh_head_inertia(spec)` returns a deep copy
of the spec in which only the `Clubhead` solid's central inertia tensor changes.
Nothing calls it by default and no stored model changes. The tensor is a
geometry-derived estimate, not a measurement.

## Method

The drawn head body from `load_club_head` (closed, hosel excluded) is given
uniform density and the stored mass $m$. Its central tensor $I_h$ in the head
frame is integrated by `bunkershot3d` `compute_mass_properties`, then rotated to
the club-body frame by $R$ = face roll after head-to-club rotation, mirrored in
club $x$ for a left-handed golfer: $I_c = R I_h R^T$, in kg m². Woods are
refused because a hollow head is not a uniform solid. A mass whose tensor is not
finite and positive definite in floating point (overflow, or moments below the
smallest normal number) is refused with `ValueError`.

For the public 7-iron fixture ($m = 0.268$ kg) the principal moments are
4.210e-5 (heel to toe), 1.2408e-4 and 1.5546e-4 (face normal) kg m².

## Limits

The mesh centroid is about 35.7 mm from the point where the model places the
head mass. This function does not move that point. Decide it together with the
tensor, and refit affected trajectories, before adoption.

Reproduce with `python3 -m pytest tests/unit/biomechanics/test_clubhead_inertia.py`.
