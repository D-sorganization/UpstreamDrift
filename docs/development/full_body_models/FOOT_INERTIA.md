# Neutral Foot Inertia

`biomechanics.foot_inertia_partition.foot_inertias(spec, side)` returns
replacement mass, center and central inertia for each of three bodies. Each
result uses its own spec body frame. The input, stored fits, geometry, joint
frames and contact law stay unchanged. This is an unvalidated generic estimate.

## Reference and Frame

Use the complete `foot_heel_ttip` row from Table 4 in
`body_segment_parameters/data/de_leva_1996_table4.json`. The embedded
mass fraction, center fraction and three radii must match one row together.
Use the spec's subject mass in kg and heel-to-toe length $L$ in m, which
may be scaled. The neutral calcaneus frame has origin at the assumed heel,
$x$ forward, $y$ dorsal and $z$ right. Only the longitudinal coordinate of
the center comes from the row. The height $0.10L$ and zero lateral offset
are modeling assumptions. The longitudinal, sagittal and transverse radii
map to $x,y,z$ respectively, consistent with the character builder's foot
axes after permutation. For whole mass $M$ and dimensionless radii $k_i$,
the diagonal central moments are $M(Lk_i)^2$ in kg m².

## Three-Body Allocation

1. Normalize the three original positive masses to sum to $M$. Keep the
   talus and toe centers. For aligned neutral joint frames, the child origin
   in parent coordinates is the base translation minus the follower
   translation. Reverse this shift for the talus. Each body must have a
   single solid placed at identity.
2. Set the calcaneus center to $(Mc-m_t c_t-m_s c_s)/m_c$, where $t$ is
   talus, $s$ is toes and $c$ without a subscript is the whole-foot center.
3. Model the talus as a uniform sphere of radius $0.09L$ and the toe group
   as a uniform ellipsoid of semi-axes $(0.12,0.055,0.16)L$. These are
   explicit size priors, independent of the visual meshes. No calibration
   data were used. Subtract both central tensors and all three parallel-axis
   contributions $m_i[(d_i^T d_i)I-d_i d_i^T]$ from the whole tensor,
   with $d_i=c_i-c$. Keep the off-diagonal residual on the calcaneus.
4. Recombine with the shared rigid-inertia routine. Each mass, center and
   tensor component must agree within $10^{-12}$ in its SI unit, with no
   relative allowance. Require strict principal-moment triangle inequalities.
   All gyration radii must exceed $0.02L$ and stay below $0.10L$ for talus,
   $0.35L$ for calcaneus and $0.20L$ for toes. These broad screening bounds
   reject oversized placeholders. They do not validate anatomy.

## Reproduction and Limits

Run `python3 -m pytest -m unit tests/unit/biomechanics/test_foot_inertia_partition.py`.
The public iron fixture starts at 1.650645 kg per foot. The 78 kg subject
target gives 1.068600 kg, split into 0.068211, 0.852643 and 0.147746 kg.
The talus gyration radius becomes 0.014691 m. Moving the toe joint to
0.70 m makes the residual impossible and raises an error. No clipping or
fallback tensor is applied.

Closure holds at zero subtalar and toe angles. Articulation changes the
composite inertia. Refit and compare dynamics before adopting this split
in a production model. No trajectory or subject-specific validation was run.

## Opt-In Spec Copy (`with_foot_inertias`)

`foot_inertia_partition.with_foot_inertias(spec)` returns a deep copy of the
spec with `mass_kg`, `com_m` and `inertia_com_kg_m2` replaced on the talus,
calcaneus and toe solids of both feet. Nothing calls it by default and no
stored model changes. The values are the unvalidated generic estimate above,
not a measurement of any golfer. On the public iron and driver fixtures total
mass falls by 1.1640908 kg, so trajectory refits must precede any adoption.
