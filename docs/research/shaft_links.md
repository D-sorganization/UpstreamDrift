# Conservative Shaft Links

Use [shaft_links.py](../../src/shared/python/club_fitting/shaft_links.py)
with an [assembled club](club_assembly.md). Partition its installed
length L into N equal intervals. Split integration at every material knot.
Use eight-point Gauss–Legendre quadrature on each piece. For linear density
the mass integrands through degree three are integrated exactly up to
roundoff. With dm = density times ds, store mass, the absolute centroid
c = integral(s dm)/mass and transverse central inertia integral((s−c)² dm)
in kg, m and kg·m². The axial line inertia vanishes. Add grip and head once
outside the chain. Use the parallel-axis theorem when recombining.

## Static Benchmarks and Ranking

Bend and twist stiffness in N·m/rad are reciprocals of integrated 1/EI
and 1/GJ. The contribution to small-deflection tip compliance for a
cantilever under transverse end load is the integral of (L−s)²/EI in m/N.
Uniform totals must match L/EI, L/GJ for rotational compliance and
L³/(3EI) for translation. Variable rigidity uses numerical quadrature.
This does not qualify transient dynamics, modal damping or measured shafts.

Run `python -m pytest tests/unit/club_fitting/test_shaft_links.py`.
The synthetic tapered benchmark checks all three mass moments for generated
counts from 1 to 40 at relative tolerance 1e-12. The uniform benchmark
uses 1, 4 and 12 links. Compare two higher-is-better scores within one
delivery model at 4 and 12 links. Overlapping symmetric uncertainty bands
at either count mean a tie. A reversal is unresolved and awards no winner.
Stable ordering alone does not establish absolute error bounds.
