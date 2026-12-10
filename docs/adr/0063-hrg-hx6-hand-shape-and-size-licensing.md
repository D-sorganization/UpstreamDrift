# ADR-0063: HRG-HX6 Hand Shape and Size Asset Licensing Decision

- Status: Proposed (owner sign-off required; see Sign-Off Record)
- Date: 2026-12-09
- Decision Makers: qwen (agent draft); repository owner (sole sign-off authority)
- Related Issues/PRs: #13763 (HX6); #13760 and #13840 (HX3 ANSUR hand size);
  #13762 and ADR-0057 (HX5 hand option); #13330 (M8 MyoHand fixture);
  #15147 (MyoHand visual backend); epic #15150; #6781 (`docs/legal/licenses.md`)

## Context

Hand shape and size can come from three families of source, each with
different legal terms:

1. **Statistical body/hand models** - MANO and SMPL-X (MPI-IS / Max Planck
   Gesellschaft). UpstreamDrift has an optional SMPL-X mesh backend in
   `src/shared/python/humanoid_character_builder/generators/_mesh_smplx.py`.
2. **Anthropometric surveys** - ANSUR II (2012 U.S. Army survey, public since
   2017) and Greiner 1991 (U.S. Army hand anthropometry). ANSUR-derived
   aggregate ratios already ship in `src/shared/python/hand_size.py`,
   `model_appearance/`, and related modules (HX3, #13760).
3. **Musculoskeletal hand models** - myoHand through MyoSuite / `myo_sim`.
   The `myo_sim` submodule is pinned at
   `33f3ded946f55adbdcf963c99999587aadaf975f`; the `myohand` visual backend
   registers with `default_enabled=False`, and the generated bilateral grip
   fixtures reference the submodule instead of copying its meshes.

No MANO/SMPL-X model file or parameter set is tracked: `git ls-files` finds no
`SMPLX_*.npz` or MANO asset. The SMPL-X loader reads only a user-supplied
`model_dir` or an existing local install directory; it never downloads models.

## Licence Register (Verified 2026-12-09)

| Source | Version / pin | Exact licence name | Commercial use | Redistribution | Verified from |
| --- | --- | --- | --- | --- | --- |
| SMPL-X model and code | No version published; copyright MPI-IS / MPG | "Software Copyright License for non-commercial scientific research purposes" | Prohibited; separate licence via Meshcapade | Prohibited: single-user, no distribution, one archive copy only | `smpl-x.is.tue.mpg.de/modellicense.html` |
| MANO model | No version published; copyright 2020 MPG | "Software Copyright License for non-commercial scientific research purposes" (MPI-IS and MPI for Biological Cybernetics) | Prohibited; separate licence via `ps-license@tue.mpg.de` | Prohibited: single-user, no distribution | `mano.is.tue.mpg.de/license.html` |
| ANSUR II public CSVs | 2012 survey; public 2017; NATICK/TR-15/007 | No explicit licence or distribution statement published by the distributor; U.S. Army survey data | Not stated | Not stated; UpstreamDrift uses aggregate summary constants only | `openlab.psu.edu/ansur2` (no terms of use on the page) |
| Greiner 1991 hand anthropometry | U.S. Army Natick technical report; report number not yet captured | Not verified | Not verified | Not verified | Not in repository |
| `myo_sim` (MyoHand assets) | Submodule pin `33f3ded946f55adbdcf963c99999587aadaf975f` | Apache-2.0 (wrapper). NOTICE records MoBL upper extremity BSD-3-Clause with non-commercial terms in upstream OpenSim materials, and 2nd-Hand finger MIT | Wrapper yes; MoBL-derived assets not cleared | Attribution required; MoBL assets carry non-commercial terms | `shared/models/myosuite/myo_sim/LICENSE`; `hand_backends/assets/myohand/NOTICE` |
| MyoSuite package | `>=2.0.0` | Apache-2.0 | Yes | Per Apache-2.0 | `docs/legal/licenses.md` (#6781) |
| `smplx` Python package (optional, undeclared) | Not a declared dependency | Not verified here | Not verified | Not verified | `pyproject.toml` declares no dependency; a `smplx` pytest marker skips without model files |
| `assets/hand_cc0` | CC0 1.0 | Creative Commons Zero 1.0 Universal | Yes | Yes | `assets/hand_cc0/LICENSE.CC0.txt` |

No version number is published for the MPI-IS model licences; the exact text
at the URLs above is the citation of record. The Apache-2.0 text is the
unmodified licence of January 2004.

## Decision

1. **MANO and SMPL-X stay out of the repository.** No mesh, template,
   `.npz` parameter set, or derived weights are tracked. At most, the optional
   local-only loader may remain behind a user-supplied path, with no bundling
   and no automatic download, and must surface that the user needs their own
   MPI-IS licence. Any commercial use requires a Meshcapade licence; no
   product feature may depend on these models.
2. **ANSUR-derived summary constants may ship.** Aggregate statistics
   (means, standard deviations, percentiles, ratios) computed from the public
   CSVs may be committed when the module records the citation
   (Gordon et al. 2015, NATICK/TR-15/007), the source URL, and the SHA-256 of
   the source files, as `hand_size.py` does. Raw subject rows and the CSV
   files themselves must not be committed. New ANSUR-derived constants need
   owner sign-off before shipping.
3. **Greiner 1991 is not used** until the exact report and its distribution
   statement are captured. ANSUR II is the preferred survey source for hand
   length and breadth because it is public and already verified by hash.
4. **No myoHand mesh is vendored.** The pinned submodule reference and the
   generated MJCF that points into it may stay for research. The `myohand`
   backend stays research-only and disabled by default. MoBL lineage terms
   block redistribution until the owner clears them; the Apache-2.0 wrapper
   alone is not clearance for the mesh data.
5. **Only the owner can sign off.** Agent acceptance, a merged PR, or green CI
   is not human sign-off. Until the record below is signed, downstream
   proposals that ship new ANSUR constants or vendor hand assets are blocked.

## Alternatives Considered

1. **Bundle SMPL-X/MANO behind an automatic downloader.** Rejected: the
   licence forbids distribution and is single-user only.
2. **Replace ANSUR summary constants with Greiner 1991.** Rejected: its terms
   are unverified and ANSUR II is newer, public, and hash-verified.
3. **Vendor myoHand STL meshes for a self-contained build.** Rejected until
   MoBL terms are cleared; the submodule keeps attribution without copying.
4. **Use only the CC0 hand asset.** Viable for a commercial path but limited
   in shape and size fidelity; keep it as the fallback, not the only option.

## Sign-Off Record

| Item | Required before | Sign-off |
| --- | --- | --- |
| ANSUR-derived constants (existing HX3 set) | Any further shipping or new constants | Pending |
| myoHand mesh vendoring or redistribution | HX5 asset proposal or commercial path | Pending |
| SMPL-X local-only loader | Keeping the existing loader | Pending |

## Consequences

- Positive: one register states what is verified and what is not, so no
  blanket redistribution claim is made for any source.
- Positive: the permissive CC0 hand asset and ANSUR summary constants keep a
  commercial-clean path available without the MPI models.
- Negative: the MyoHand visual track stays research-only until the owner
  clears MoBL terms.
- Follow-up: the owner signs the record above; Greiner report details are
  captured before any use.

## Validation

- `python scripts/check_docs_governance.py` - ADR change requires this README
  index update.
- `python scripts/ci/check_adr_numbering.py` - no duplicate ADR number.
- `python scripts/check_document_title_case.py docs/adr/0063-hrg-hx6-hand-shape-and-size-licensing.md`
- `pytest tests/unit/anthropometrics/test_hand_size.py` pins the ANSUR ratios
  and their documented provenance.
- `pytest tests/unit/model_appearance/hand_backends/test_myohand_visual_backend.py`
  keeps the MyoHand backend disabled by default.
- No test may require SMPL-X model files; the `smplx` marker must skip cleanly.
