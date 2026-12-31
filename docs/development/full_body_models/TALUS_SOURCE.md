# Talus Inertia Source Audit

## Decision

Keep the two source tensors in the v2 reference for reproducibility. Their
inertia-equivalent diameters approach 320 mm. Treat them as unqualified
legacy inputs. A real equivalent ellipsoid establishes mathematical
consistency only. The source values do not establish anatomical dimensions,
the model author's intent or a negligible effect on joint loads.

Changing one tensor in isolation would change the aggregate foot inertia
and invalidate comparisons with existing fits. A replacement needs a common
foot mass, center and tensor budget across talus, calcaneus and toes
(#18149), followed by paired refits and sensitivity checks (#18152).
No fit, forward simulation or physical validation was performed here.

## Reproduction

Run from the repository root with the project dependencies available.

```sh
python -m scripts.audit_talus_source
python -m pytest -q tests/unit/scripts/test_audit_talus_source.py
```

The command reads the packaged OpenSim `golf_humanoid.osim`, this directory's
`full_body_spec_v2.json` and `build_receipt_v2.json`. It compares each native
body's mass, center of mass and complete central inertia with its single
identity-placed solid. Any difference fails the value comparison. The
OpenSim inspector expresses the Y-up source in Z-up coordinates. Undo that
rotation with the transpose for the center and with $R^T I R$ for inertia.
All products of inertia and both centers are zero in the source frames.

## Results

Both masses are 0.105364827375659 kg. The table gives the diagonal central
moments in native axis order and the range of full equivalent diameters.

| Body | Ixx (kg m²) | Iyy (kg m²) | Izz (kg m²) | Diameter Range (mm) |
| --- | ---: | ---: | ---: | ---: |
| Left | 0.001078740 | 0.000962282 | 0.000962282 | 283.33–319.97 |
| Right | 0.001081520 | 0.000973557 | 0.000973557 | 286.62–320.38 |

The shared inertia geometry routine diagonalizes the second moment matrix.
For principal moment $I_i$ and mass $m$, the radius of gyration is
$\sqrt{I_i/m}$ and the full equivalent diameter on that axis is
$2\sqrt{5(I_j+I_k-I_i)/(2m)}$. No visual minimum or scaling is applied.
Both sides reproduce the packaged source fields exactly.

## Provenance Limits

The current model and spec file hashes both differ from the historical
receipt. The command prints both sets of hashes and reports byte identity
separately from field equality. Its exit status covers the field comparison
only. The historical builder's joint reader also failed on a hand weld
without two inline offset frames. The XML inspector reads body properties
independently of that joint layout. This audit establishes agreement of
the current files, leaving the original build provenance unresolved.
