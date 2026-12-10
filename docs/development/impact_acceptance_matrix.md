# Impact Acceptance Matrix (Issue #9550, Epic #9546)

Machine-readable record: [`src/config/impact_acceptance.json`](../../src/config/impact_acceptance.json),
gated by `tests/config/impact_acceptance/test_impact_acceptance_matrix.py`.
This page restates it for review; the JSON is authoritative.

| Field                                               | Value                                                                                                                                 |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Audit snapshot (UpstreamDrift / Tools)              | `1f69a51fce997932f04a6ad1dd95bf4d065ba971` / `3d93bb2c89813e17551814d3be7e895f791e29af` (2026-09-04)                                  |
| Reconciled against (UpstreamDrift source / Tools pin) | `b8daa3cfe6aba1a8986fbff8de5b014ba2fe012e` / `0d683c5233bfc37a5119182481a33d12a1b32099` (2026-12-10 UTC; Tools PR #6322) |
| Release claim                                       | `code_verified_only`; no predictive-accuracy claim                                                                                    |
| Supported Python matrix                             | 3.11 and 3.12 (CI Standard); 3.12 for the lock and Docker image                                                                       |

## Model-Capability Matrix

### Current Provider Pin Reconciliation

Tools PR #6322 publishes `0d683c5233bfc37a5119182481a33d12a1b32099`, which carries the pressure-drop-v2 finite-output guard consumed by UpstreamDrift PR #16495. The Impact Explorer web source is unchanged between the #6315 and #6322 pins, so the rebuilt bundle serves the same 76 assets (five JavaScript), 2,804,364 bytes, with the #6322 revision stamped into the runtime descriptor, exact mount/digests and the missing-file 404. Built with Node 22.24.0/npm 10.9.9, then served and verified with Python 3.12.13, FastAPI 0.142.2 and httpx 0.28.1 from the repository virtual environment. The served receipt is [`PR_16495_IMPACT_SERVED_RECEIPT.json`](feedback_controls/PR_16495_IMPACT_SERVED_RECEIPT.json).

Reproduce from the pinned revision:

```bash
cd vendor/ud-tools/src/rate_of_closure/web
npm ci --no-audit --no-fund
rm -rf dist
export ROC_RELEASE_REVISION=0d683c5233bfc37a5119182481a33d12a1b32099
npm run build -- --base=/impact-explorer-app/
node release/generateReleaseArtifacts.mjs
cd ../../../../..
python scripts/ci/verify_impact_explorer_bundle.py \
  --dist vendor/ud-tools/src/rate_of_closure/web/dist \
  --expected-revision 0d683c5233bfc37a5119182481a33d12a1b32099 \
  --receipt docs/development/feedback_controls/PR_16495_IMPACT_SERVED_RECEIPT.json
python -m pytest tests/config/impact_acceptance/test_impact_acceptance_matrix.py
```

### Previous #6315 Provider Pin Reconciliation

Tools PR #6315 publishes `193348d69f4a95dbfbab7f9db36b82f6044541ae`, which carries the baghouse finite-output guard consumed by UpstreamDrift PR #16482. From UpstreamDrift source `3be90869ed62733271ca45de6691f9e1c4d96f15`, all 28 applicable matrix/capability probes passed before advancing the reconciliation metadata; the exact-pin probe was excluded until that advance. The exact pinned checkout was built with Node 22.24.0/npm 10.9.9, then served and verified with Python 3.12.13, FastAPI 0.142.2 and httpx 0.28.1 from the repository virtual environment.

Verification covered 76 assets, five JavaScript assets, 2,804,364 bytes, exact revision/mount/digests and the missing-file 404. The served receipt is [`PR_16482_IMPACT_SERVED_RECEIPT.json`](feedback_controls/PR_16482_IMPACT_SERVED_RECEIPT.json). The complete matrix and repository-standard checks are rerun after the reconciliation update; results are recorded in the PR validation receipt. No asset-count or byte-count measurement is copied from the historical receipts below.

Reproduce from the pinned revision:

```bash
cd vendor/ud-tools/src/rate_of_closure/web
npm ci --no-audit --no-fund
rm -rf dist
export ROC_RELEASE_REVISION=193348d69f4a95dbfbab7f9db36b82f6044541ae
npm run build -- --base=/impact-explorer-app/
node release/generateReleaseArtifacts.mjs
cd ../../../../..
python scripts/ci/verify_impact_explorer_bundle.py \
  --dist vendor/ud-tools/src/rate_of_closure/web/dist \
  --expected-revision 193348d69f4a95dbfbab7f9db36b82f6044541ae
python -m pytest tests/config/impact_acceptance/test_impact_acceptance_matrix.py
```

Use a clean build directory: the release producer fails closed if descriptors already exist. This software recheck does not advance predictive accuracy, physical qualification, packaging installation, restart or offline acceptance. Historical evidence and claim scope remain unchanged.

### Previous #6314 Provider Pin Reconciliation

Tools PR #6314 publishes `a239d250d3bf9a3856a90644d419bec260783e8d`, which carries the pressure-drop finite-output guard consumed by UpstreamDrift PR #16470. From UpstreamDrift source `9aca8f299e5fec003942640d15978f53b8d79fc0`, all 28 applicable matrix/capability probes passed before advancing the reconciliation metadata; the exact-pin probe was excluded until that advance. The exact pinned checkout was built with Node 22.24.0/npm 10.9.9, then served and verified with Python 3.12.13, FastAPI 0.142.2 and httpx 0.28.1 from the repository virtual environment.

Verification covered 76 assets, five JavaScript assets, 2,804,364 bytes, exact revision/mount/digests and the missing-file 404. The served receipt is [`PR_16470_IMPACT_SERVED_RECEIPT.json`](feedback_controls/PR_16470_IMPACT_SERVED_RECEIPT.json). The complete matrix and repository-standard checks are rerun after the reconciliation update; results are recorded in the PR validation receipt. No asset-count or byte-count measurement is copied from the historical receipts below.

Reproduce from the pinned revision:

```bash
cd vendor/ud-tools/src/rate_of_closure/web
npm ci --no-audit --no-fund
rm -rf dist
export ROC_RELEASE_REVISION=a239d250d3bf9a3856a90644d419bec260783e8d
npm run build -- --base=/impact-explorer-app/
node release/generateReleaseArtifacts.mjs
cd ../../../../..
python scripts/ci/verify_impact_explorer_bundle.py \
  --dist vendor/ud-tools/src/rate_of_closure/web/dist \
  --expected-revision a239d250d3bf9a3856a90644d419bec260783e8d
python -m pytest tests/config/impact_acceptance/test_impact_acceptance_matrix.py
```

Use a clean build directory: the release producer fails closed if descriptors already exist. This software recheck does not advance predictive accuracy, physical qualification, packaging installation, restart or offline acceptance. Historical evidence and claim scope remain unchanged.

### Previous #5724 Provider Pin Reconciliation

The merged Tools PR #5724 publishes `160c9c785e4559067e2b532f189227f662f50579`. From UpstreamDrift source `e97e6c98519c5b9933c5a38324c3ba0c01785b5f`, all 28 applicable matrix/capability probes passed before advancing the reconciliation metadata; the exact-pin probe was excluded until that advance. The exact published checkout was built with Node 22.23.2/npm 10.9.8, then served and verified with Python 3.11, FastAPI and httpx from the isolated project validation environment.

Verification covered 76 assets, five JavaScript assets, 2,804,364 bytes, exact revision/mount/digests and the missing-file 404. The served receipt is [`SHOT_PATTERN_PUBLISHED_TOOLS_IMPACT_SERVED_RECEIPT.json`](feedback_controls/SHOT_PATTERN_PUBLISHED_TOOLS_IMPACT_SERVED_RECEIPT.json). The complete matrix and repository-standard checks are rerun after the reconciliation update; results are recorded in the PR validation receipt. No asset-count or byte-count measurement is copied from the historical receipts below.

Reproduce from the published pin:

```bash
cd vendor/ud-tools/src/rate_of_closure/web
npm ci --no-audit --no-fund
export ROC_RELEASE_REVISION=160c9c785e4559067e2b532f189227f662f50579
npm run build -- --base=/impact-explorer-app/
node release/generateReleaseArtifacts.mjs
cd ../../../../..
python scripts/ci/verify_impact_explorer_bundle.py \
  --dist vendor/ud-tools/src/rate_of_closure/web/dist \
  --expected-revision 160c9c785e4559067e2b532f189227f662f50579
python -m pytest tests/config/impact_acceptance/test_impact_acceptance_matrix.py
```

Use a clean build directory: the release producer fails closed if descriptors already exist. This software recheck does not advance predictive accuracy, physical qualification, packaging installation, restart or offline acceptance. Historical evidence and claim scope remain unchanged.

### Historical F07 Provider Pin Reconciliation

The provider follow-up #12246 advances the Tools dependency to the merged
triangle-lamina provider revision. The existing exact-pin test first failed
against the old reconciliation record. Before updating that record, all 26
other matrix/capability probes passed. An archive of the exact new Tools pin
was built on <host> with Node 25.9.0/npm 11.12.1, then the transferred
bundle was actually served and verified locally with Python 3.13.5,
FastAPI 0.128.0 and httpx 0.28.1. Verification covered 76 assets, five
JavaScript assets, 2,801,426 bytes, exact revision/mount/digests and the
missing-file 404. The complete matrix suite then passed all 27 tests. The immutable served receipt is
[`F07_PROVIDER_12246_IMPACT_SERVED_RECEIPT.json`](feedback_controls/F07_PROVIDER_12246_IMPACT_SERVED_RECEIPT.json).

The source archive SHA-256 is
`8425b48a6446139b660ccc8cf7f27a33f3fc1f574d575a2cb03cf2cb9446fee7`;
the transferred bundle archive SHA-256 is
`24343fc598c573ca4c899559000a9cb47d9a94ca1b00d3211c545e66d52bd91f`.
This exact-pin software recheck does not advance physical qualification or
predictive accuracy. Historical receipts below retain their original pins.
Reproduce this historical check using the build/serve commands below with the historical pin
`6b6e4be55e7086a33db43b36d2632765be619bde` in both revision arguments.

### Previous F09o Pin Reconciliation

F09o #12044 integrates the F01b/private-consumer branch `d232efcc69` into the
F09n base shown above. Before advancing the JSON, all 26 applicable capability
probes passed and the new Tools bundle was built and actually served/verified:
76 assets, five JavaScript assets, 2,801,426 bytes, exact revision/mount/digests,
and the missing-file 404. The complete matrix suite then passed all 27 tests.
Retain the original pin-drift RED receipt. The new served receipt is
`docs/development/feedback_controls/F09O-IMPACT-SERVED-RECEIPT.json`.

The diagnostic build used <host>'s Node 25.9.0/npm 11.12.1. Its existing
native SDK environment lacked FastAPI, so the transferred built bundle was
verified locally with Python 3.13/FastAPI 0.128.0/httpx 0.28.1. No native SDK
environment was modified. These actual versions are separate from the CI
authority's Node 22/Python 3.11/FastAPI 0.136.3; no toolchain-equivalence claim
is made. The F09o turnover binds the source archive, integration inputs and
executed evidence. This remains software correctness evidence only.

Reproduction from a complete checkout of the admitted Tools pin:

```powershell
$env:ROC_RELEASE_REVISION = '86d0f28b1cc5acf61185e07e320c816c2d005512'
Push-Location vendor/ud-tools/src/rate_of_closure/web
npm.cmd ci --no-audit --no-fund
npm.cmd run build -- --base=/impact-explorer-app/
node.exe release/generateReleaseArtifacts.mjs
Pop-Location
python3 scripts/ci/verify_impact_explorer_bundle.py `
  --dist vendor/ud-tools/src/rate_of_closure/web/dist `
  --expected-revision 86d0f28b1cc5acf61185e07e320c816c2d005512
python3 -m pytest tests/config/impact_acceptance/test_impact_acceptance_matrix.py
```

### Previous T01 Pin Reconciliation

On 2026-10-09, the exact merged Tools pin
`2e7665111b06f92ffbfe178b92d74d6a81c95388` was rechecked from UpstreamDrift
`62951330bb` before advancing JSON reconciliation metadata. All 26 applicable
matrix/capability checks passed, followed by a clean web build and actual
served-bundle verification: 76 assets, five JavaScript assets, 2,801,426 bytes,
the declared mount/revision and a missing-artifact 404. The receipt is
`docs/development/feedback_controls/T01_IMPACT_SERVED_RECEIPT.json`.
This updates exact-pin software evidence; predictive accuracy, physical
reference data and cross-runtime numerical scenario parity remain open.

Library: `src/shared/python/physics/impact_model` (SI units; caller's frame,
face normal `n`; friction spin axis `t x n`). Each row is probed against the
shipping code by the gate, so the table cannot describe a model that no
longer exists.

| Model           | Contact                                   | Tangential spin               | Gear effect                           | Inertia                         | COR                         | Shaft / grip | Numerical limits                                                                                                                                       |
| --------------- | ----------------------------------------- | ----------------------------- | ------------------------------------- | ------------------------------- | --------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `rigid_body`    | instantaneous (0 s)                       | supported (Coulomb, capped)   | empirical overlay via solver API only | scalar MOI effective mass       | constant (`params.cor`)     | not modelled | closed form; friction impulse capped at 2/7·m·v_t; needs non-zero face normal                                                                          |
| `spring_damper` | finite, integrated (~0.61 ms at defaults) | supported (Coulomb, capped; as rigid_body) | empirical overlay via solver API only | scalar MOI in tangential cap only | constant (`params.cor` sets the damping) | not modelled | semi-implicit Euler, dt 1e-7 s, 5 ms / 1e5 N caps; damping derived from COR; smash ~1.47 at defaults |
| `finite_time`   | finite, **reported only**                 | supported (as rigid_body)     | empirical overlay via solver API only | scalar MOI effective mass       | constant                    | not modelled | delegates to rigid_body; duration is the input parameter (0.5 ms default)                                                                              |

A model lacking spin support returns the pre-impact spin unchanged; the
product must present that as _unavailable_, never as a predicted zero-spin
result. The gear-effect overlay is `offset × speed × scale` with a
user-supplied factor — an empirical relation, not a rigid-body prediction —
and is applied only through `ImpactSolverAPI.solve_pre_impact_state`.

## Golden Coverage (Item 2)

Covered in the gate, all SI: centered vs 20 mm toe strike, no-hit (zero
approach → zero launch and spin), 20 vs 60 m/s (constant smash factor),
backspin sign for a lofted strike, normal-direction momentum conservation,
passivity (kinetic energy never increases) and spring-damper time-step
convergence. Not covered here: left/right and loft/path/attack
decompositions, imperial conversion, external impulses and instantaneous
limits across the Tools explorer models — provider-owned goldens (Tools #4251).

## Installed Product Evidence (Item 4)

CI Standard `impact-explorer-web-build` builds the pinned Tools bundle from a
clean checkout with `--base=/impact-explorer-app/`, stamps Tools' release
artifacts with the gitlink (`ROC_RELEASE_REVISION`), then
`scripts/ci/verify_impact_explorer_bundle.py` serves `dist` through the
`/impact-explorer-app` mount contract and checks what a client receives:
`index.html` stamped with the pinned revision, every manifest asset served
with its SHA-256 (76 assets, 5 JavaScript at this pin), all references under
the base path, and a 404 — not the index fallback — for a missing artifact.
The receipt is uploaded as `impact-explorer-bundle-receipt-<sha>`.

Historical September 18 reproduction (Windows, Node 25; CI's Node 22 is the
authority):

```text
npm ci && MSYS_NO_PATHCONV=1 npm run build -- --base=/impact-explorer-app/
ROC_RELEASE_REVISION=62e8cdbf9c9f5f8a43a0342059f825e8fa78f8e1 node release/generateReleaseArtifacts.mjs
python3 scripts/ci/verify_impact_explorer_bundle.py --dist vendor/ud-tools/src/rate_of_closure/web/dist \
    --expected-revision 62e8cdbf9c9f5f8a43a0342059f825e8fa78f8e1
PASS: {"mount": "/impact-explorer-app", "assets_verified": 76, "javascript_assets": 5, "total_bytes": 2743316, "missing_artifact_status": 404, ...}
```

Without `MSYS_NO_PATHCONV=1` the Git-Bash shell rewrites the base path to
`/Program Files/Git/impact-explorer-app/` and the verifier fails — the
mis-based bundle that an HTTP 200 on `index.html` would have hidden.

## Outstanding Items

| Item | Status  | Blockers           | Owner      |
| ---- | ------- | ------------------ | ---------- |
| 2    | partial | #9546, Tools #4251 | unassigned |
| 3    | open    | #9546, Tools #4251 | unassigned |
| 4    | partial | #9417              | unassigned |
| 5    | open    | #9546              | unassigned |
| 6    | partial | #9546              | unassigned |

Item 6 changed `tools.rate_of_closure` in the feature-parity registry from
`parity` to `gap` (#9546): both runtimes execute the same pinned Tools
revision and the web mount serves verified artifacts, but no saved scenario
has been compared numerically across the PyQt and web runtimes yet.

## Scope Limitations

Acceptance here is qualified to the tested central-contact model
(`claim_scope` in `src/config/impact_acceptance.json`, issues #11846/#11847).
Numerical consistency does not validate off-center club rotation, real shaft
dynamics, or player populations; empirical validation against physical
reference data is deferred (item 3). Preset club inputs in reports are
illustrative, not measured player data or complete manufacturer
specifications.

## Claim Boundary

Synthetic fixtures and agreement with another implementation are code
verification. Nothing here — and none of the audit's 16 library tests —
supports a polished or predictive delivery claim; that requires the physical
reference datasets and predeclared error criteria of item 3, recorded
through the design-manual governance pathway.
