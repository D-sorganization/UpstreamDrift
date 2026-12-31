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
python3 -m scripts.audit_talus_source
python3 -m pytest -q tests/unit/scripts/test_audit_talus_source.py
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

## Receipt Provenance

The audit reports three independent checks. Only the first sets the exit
status (0 for agreement, 1 for a field difference).

- `matches_packaged_values` compares the two talus solids with the current
  packaged model.
- `matches_receipt_spec_content` compares the entire parsed spec with the
  receipt's `spec_sha256` using the builder's canonical JSON digest. It
  passes, including after reformatting.
- `matches_receipt_bytes` requires both current files to match their original
  byte hashes. It fails. The spec's layout and line endings have changed,
  and the packaged OpenSim file was edited after the receipt.

At revision `307c7f62ca`, the packaged OpenSim file matches the receipt
byte for byte. The upper-body geometry and pelvis-offset receipt also
match. The builder script matches after converting LF to CRLF. Serializing
the current spec with sorted keys, two-space indentation, a final newline
and CRLF reproduces `spec_file_sha256`.

The joint reader loads 23 bodies from that original model and the parent
of `07d7ef9428`. Starting at `07d7ef9428`, the `hand_l_to_club` weld lacks
the two inline offset frames the reader expects, causing an `IndexError`.
The XML inspector reads bodies independently. Both talus masses, centers
and inertia components are unchanged across these revisions.

One input remains unresolved. The committed `returned81_candidate.json`
has the recorded internal `source_sha256`, but neither LF nor CRLF
reproduces its recorded file hash. This limits full build reproduction.

### Reproduce the File Comparisons

From a checkout containing the receipt revision, run the following in
the repository root. Each row names the matching serialization, if any.

```sh
python3 - <<'PYTHON'
import hashlib
import json
import subprocess
from pathlib import Path

models = Path("docs/development/full_body_models")
receipt = json.loads((models / "build_receipt_v2.json").read_bytes())

def check(name, raw, expected):
    lf = raw.replace(b"\r\n", b"\n")
    variants = {"LF": lf, "CRLF": lf.replace(b"\n", b"\r\n")}
    print(name, [k for k, v in variants.items() if hashlib.sha256(v).hexdigest() == expected])

for name, expected in receipt["inputs"].items():
    path = name.replace("\\", "/")
    check(path, subprocess.check_output(["git", "show", f"307c7f62ca:{path}"]), expected)

spec = json.loads((models / "full_body_spec_v2.json").read_bytes())
text = json.dumps(spec, indent=2, sort_keys=True) + "\n"
check("spec", text.encode(), receipt["spec_file_sha256"])
PYTHON
```
