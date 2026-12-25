---
issue: 16852
summary: "Generic local wrist-IMU sidecar contract: scrub private partner name from the public tree"
---

# Capture Rig: Generic Local Wrist-IMU Sidecar Contract (#16852)

## Why

The public `UpstreamDrift` tree named a private partner repository in code, configuration,
documentation, tests and the operator CLI: the repository name, two of its issue numbers, its
Python module and its sensor transport aliases. That is a standing disclosure in a public repo.
No BLE UUIDs or protocol opcodes leaked, so nothing needs a history rewrite; this is a forward
scrub.

## What Changed

- The vendor-named rig subpackage becomes `src/motion_capture/rig/wrist_imu/`. The settings class,
  its loader and the record entry point lose the vendor prefix and are now `WristImuSettings`,
  `load_wrist_imu_settings` and `record_with_wrist_imu`.
- The vendor-named settings file becomes `src/config/capture_rig_wrist_imu.json`.
  Schema moves to `capture-rig-wrist-imu/1`, and every `*_basis` string states the contract in
  vendor-neutral words.
- `sidecar_module` defaults to the generic entry point `wrist_imu_sidecar.app`, and
  `expected_wrists` defaults to the operator's own labels `wrist_lead` / `wrist_trail` instead of
  hardware aliases.
- Wrist names are declared, never guessed. At launch the rig reads the sensor names the app
  reports on `/v1/health`: an exact match to a label wins, and any other name must appear in the
  operator's explicit alias map — `wrist_aliases` in the settings file, or the JSON object named by
  `UPSTREAMDRIFT_CAPTURE_RIG_WRIST_ALIASES` so the app's transport names stay out of this public
  tree. An unpaired or unexpected name, or a map entry that contradicts a reported name, stops the
  take before anything is recorded with a typed `WristAliasMismatch`. Report order is never used
  as a pairing rule: a positional guess would label the wrong wrist and report the wrong timing
  quality while still writing a manifest. Unreadable or duplicated sensor entries fail loudly.
  The shipped settings file carries `"wrist_aliases": {}` and a basis string saying why.
- Output boundary: notices, exception text and the saved manifest carry only the configured wrist
  roles and counts, never the app's raw sensor names. An opt-in local diagnostics file
  (`UPSTREAMDRIFT_CAPTURE_RIG_LOCAL_DIAGNOSTICS`) is the only sink for those names, so the file
  stays on the operator's machine and is never attached to a report. A sentinel test proves both
  directions on success and failure: the planted name is absent from every outward string, and
  present in the local log.
- The export boundary is a closed contract, not a convention. `expected_wrists` must come from the
  fixed role vocabulary (`wrist_lead`, `wrist_trail`) because it is serialized into notices and the
  manifest; an operator's own display or hardware names stay local in the alias map. The `imu`
  block has its own schema id `capture-rig-wrist-imu-block/1`, a fixed reason-code set, an exact
  timing key set and wrists `{expected, present, missing}` derived from `expected`.
  `WristImuExportBlock` checks that contract in `__post_init__` and emits it in `to_dict`, so an
  unexpected role, field or reason code is refused rather than dropped. Construction also
  validates and freezes: nested timing values are type-checked and copied into immutable
  mappings and tuples, sequences become tuples, and the session and swing ids must be canonical
  UUID strings. A caller's dict mutated after construction cannot change the saved evidence, and
  a string where a number belongs is refused. `to_dict` returns a fresh plain document.
  Timing maps name exactly the roles of the take, the arrival clock may never claim an exposure, and
  the `complete` verdict requires its evidence (every role, the session id, a marked swing and the
  whole timing record), so a block built outside the capture path cannot mark an incomplete take
  finished. A take that streamed no record for a wrist is labelled `partial_imu` with the
  reason code `wrist_records_incomplete`.
- The sidecar's `hm.v1` stays the internal wire identity. `protocol_document` and `event_document`
  treat every response, event and health sensor as a closed document (exact field sets and
  shapes), so an unknown field or type fails closed, and rejected wire text goes only to the local
  diagnostics sink. A test asserts that a scrubbed export and a sidecar protocol record are
  different documents, not one type under two names.
- Settings errors carry field codes instead of values: `WristImuSettingsError(field, code)`
  always renders exactly `field: code`. The raw detail is handed to the opt-in local diagnostics
  sink and never stored on the exception, and the underlying cause is suppressed, so enabling
  diagnostics cannot change one byte of the operator-visible message and nothing that logs or
  serialises the exception can export configuration. Alias-file failures are `wrist_alias_file:
unreadable|invalid_json|invalid_mapping`, plus `conflicting_entry` for contradicting map entries;
  `export_fields()` marks the detail as local-only. The shared sink writer
  (`settings.note_local`) contains every failure the file API reports, so a broken diagnostics file
  cannot displace a typed refusal on either route.
- `CaptureInfo.from_dict` refuses a non-object entry and any field outside the dataclass contract
  without echoing its value, and `register_capture` re-validates every existing entry through it
  before writing normalized entries, so a private label in the manifest is never round-tripped.
- Three leak paths are covered by tests written red first, each failing closed on an unexpected
  field: transport (`test_transport_contract_16852.py`), mismatched aliases
  (`test_operator_alias_settings_16852.py`, rewritten for field codes) and native capture
  (`test_capture_registry.py`, `test_export_contract_16852.py`).
- `AdvancedLabelCatalog.__init__` re-checks the private-token deny-list over every entry field, so
  a hand-built catalog cannot bypass the rule that the JSON loader applies to raw file text.
- The operator alias map rejects a blank wrist label and reports invalid JSON as a typed
  `WristImuSettingsError` instead of a bare decoder error.
- Known limits of the scrub guard, documented rather than claimed away: it is a substring scan,
  so separator variants, percent-encoding, Unicode normalisation and split string literals pass
  it, and it does not stop a repository name in free text. It is a regression tripwire, not a
  general de-identification guarantee.
- `HmClient` becomes `WristImuClient`, and the test fixtures lose the `hm` abbreviation. The
  sidecar's own wire schema id stays `hm.v1` as `SIDECAR_PROTOCOL_SCHEMA`: it identifies the
  internal record the app sends, is never written into the scrubbed export, and a comment at the
  constant says so.
- Operator CLI: `record --wrist-imu` replaces the vendor-named flag. Help text, module
  docstrings, `docs/help/capture_rig.md`, `SPEC.md` and `DEVELOPMENT_LOG.md` follow.
- `src/tools/capture_rig/exposure_and_labels.py`: the label deny-list no longer spells out a vendor
  literal. It keeps rejecting that leak class through a fragment-assembled token, because the
  remaining rules (`/users/`, `/home/`, `c:\\`, `file://`, `@`) cover host paths and file URLs only
  and would not match the repository name in a shipped tooltip.
- New guard test `tests/motion_capture/rig/test_public_scrub_16852.py` scans every text file in
  the repository for the private identifiers. It failed before this change and passes after, so a
  later regression in any single file is caught. Public market analysis of the commercial product
  of the same name is allowlisted by path, and every other forbidden token stays enforced there.
- The guard forbids the hyphenated repository slug, not only the unhyphenated stem, the module
  name and the issue-ref suffix. That slug is the dominant form of the original leak (`SPEC.md` and
  `docs/help/capture_rig.md` both used it), so omitting it left the exact regression prose most
  likely to recur undetected. Two planted-leak controls now prove every forbidden token is live
  rather than merely listed.

## What Did Not Change

- The localhost sidecar architecture is intact: one supervised child process, fixed loopback port
  with a loud collision failure, a fresh stdin token that never reaches argv, a job object or
  parent-PID watchdog so a crash cannot orphan it, a read-only diagnostics page, and UpstreamDrift
  owning the session and swing ids.
- The wrist-IMU API v1 wire contract, the ADR-0041 timing labels and the `imu` manifest block.

## Compatibility

This is a deliberate break of three surfaces: the CLI flag, the settings file path, and the
Python import path. Nothing outside the rig package imported the old names, and the only consumer
of the CLI flag is the operator.

## Tests

`python -m pytest tests/motion_capture/rig tests/tools/capture_rig/test_exposure_and_labels_16851.py`
runs green, and `ruff check` is clean on the touched paths.

Synthetic controls cover the pairing rules without depending on any sidecar build: preserved
identity, reversed report order with and without a declared map, an exact name outranking a map
entry, a partial report, a contradictory map, an extra reported sensor, a duplicated alias, and a
mapped take that never sees a tap (`unanchored`). The scrub guard's failure text is asserted to
carry paths and per-file counts only, so a red scan cannot re-publish an identifier in a public CI
log.

## Review Residuals Closed

Recording completion and synchronization quality are separate facts. `complete`
means every expected wrist supplied records for the take; `unanchored` means no
prompted tap established a relationship between wrist clocks. A fully recorded
take can therefore be complete with unanchored timing. When timing is present,
the exported record must use the fixed field set, and its quality, anchor count,
offsets, drift and uncertainty fields must agree. Contradictory hand-built
records are refused before export.

The timing record must also carry its `quality` for every verdict, not only
`complete`: the Stop summary (`summary.py`) renders `imu["timing"]["quality"]`
whatever the verdict is, so a degraded block without it exported a document the
rig's own consumer raised `KeyError` on. `_frozen_timing` now refuses a record
without `quality` (including the empty record and the omitted one), while the
measurement fields a quality does not imply stay optional —
`anchored_1tap_offset_only` requires one offset map and a non-`None`
`offset_uncertainty_s`, and the two-tap quality requires two offset maps, a
non-`None` `drift_s_per_s` and a positive `anchor_span_s`. A quality word can
therefore no longer be claimed without its own evidence, and the minimum
degraded shape (`{"quality": "unanchored"}`) still renders on the stop screen.
Both directions were written red first
(`test_a_quality_less_timing_record_is_refused_for_every_verdict`,
`test_a_partial_record_with_quality_only_still_renders`).

`SPEC.md:2766` and `docs/development/DEVELOPMENT_LOG.md:1417` reword a shipped row owned by
#16857. The scrub cannot be completed without it — the tree-wide guard would otherwise stay red —
so this change deliberately edits that row rather than collating it, and records it here.

Five residuals from the review are about what an incomplete or hostile input is allowed to
_prove_, not about what it is allowed to contain. Each was written red first and passes now:

- **Expected versus present roles** (`test_timing_offsets_must_name_every_expected_role`,
  `test_drift_offsets_must_name_every_expected_role`,
  `test_timing_offsets_refuse_a_role_the_take_does_not_expect`). The timing checker used to compare
  each offset key with the closed vocabulary, so a record that timed one wrist and skipped the
  other passed as long as the name it did use was legal. `_timing_offset_map` now receives the
  roles of the take and requires the map to name exactly those: a missing role and a role the take
  never expected are both refused. The verdict is derived from `expected`, so the export cannot be
  quieter about a wrist than the settings are.
- **`arrival_is_exposure` is always refused as `True`** (`test_an_exposure_claim_on_the_arrival_clock_is_refused`).
  `TimingAssessment.to_dict` emits `False`, so a `True` can only come from a hand-built payload, and
  accepting it would let a caller declare an exposure the arrival clock never measured (ADR-0041).
  A non-bool stays a `TypeError`; `True` is a typed `ValueError` naming the field and the rule.
- **A direct DTO cannot mark an incomplete take complete**
  (`test_a_direct_block_cannot_mark_an_incomplete_take_complete`,
  `test_a_degraded_take_keeps_its_own_evidence_optional`). `verdict="complete"` now requires the
  evidence for the claim: every expected role in `present`, a canonical `session_id`, at least one
  marked `swing_id`, and the whole timing record. `ImuRun.block` binds all four, so this refuses
  only a hand-assembled block. The producer stays honest rather than raising at export time: a take
  whose sidecar answered every command but never streamed a record for a wrist is labelled
  `partial_imu` with the new export-safe code `wrist_records_incomplete`
  (`test_a_take_without_a_record_for_every_wrist_is_not_complete`).
- **The raw settings detail left the public exception** (`test_the_exception_carries_no_public_raw_detail`).
  `WristImuSettingsError` kept the diagnostic text on `self.detail`, and anything that logs or
  serialises an exception reaches instance attributes, so the operator's configuration could leave
  the process inside an error record. The detail is now handed straight to the local sink and is
  never stored: the object carries `field` and `code` and nothing else, and `export_fields()`
  remains the outward representation.
- **A file-sink failure cannot replace a typed refusal**
  (`test_an_unusable_local_sink_still_yields_the_field_code_refusal`,
  `test_an_unwritable_local_sink_still_yields_the_typed_mismatch`). Both refusal routes wrote their
  evidence inside the raise path and guarded only `OSError`. A sink the file API rejects with
  something else — a path holding a NUL byte raises `ValueError`, not `OSError` — displaced the
  refusal with an I/O error that said nothing about the settings. One shared `note_local()` now
  writes both routes and contains the failure family the file API raises, so the caller receives
  `wrist_alias_file: <code>` or `WristAliasMismatch` whatever the diagnostics file does.

## Reviewable Split

**Decision: kept as one coherent change.** The plan below was written before the review residuals,
and cutting it now would produce a boundary no reviewer was shown:

- The first boundary is not safe to cut at this head. Residuals 4 and 5 live in the field-code
  settings error and its sink, which the plan assigns to half 1; residuals 1, 2 and 3 live in
  `WristImuExportBlock`, which it assigns to half 2. Half 1 alone would ship a closed settings
  error beside an export type that still accepts a hand-built `complete` verdict — the exact claim
  the review asked to refuse. The split's own safety test was that neither half exposes what the
  other has closed; that no longer decides the cut, because what is at stake is what a take may
  assert, and that lives on both sides.
- Mechanically the split cannot be produced from this branch without history surgery. The 3,997
  lines are already one pushed branch under review at a pinned head; this lane may not force-push,
  and re-cutting half 1 out of the existing commits means rewriting them. Building both halves as
  fresh commits means a second PR, which the lane may not open either.
- The owner confirmation the split needs — that the first boundary is safe — is not obtainable in
  this headless lane, and an unconfirmed cut is the one thing the plan says must not happen.
- The cost does not buy much: the residual work is a few hundred lines on files both halves already
  touch, so two reviews plus a rebase over `settings.py`/`session_run.py` would replace one review.

The split stays available on request: the hardening (closed transport documents, the frozen and now
evidence-bound export block, strict capture-registry entries) is separable from the outward names,
but it has to be re-derived from the current head rather than from the ordering written above.

The original plan, kept for that purpose:

1. **Scrub, pairing and guard.** The package and config rename, `record --wrist-imu`, the role
   vocabulary, the explicit alias map and pairing, the output boundary, the field-code settings
   error with its invariant message, the whole-tree guard, the docs and the change note. This half
   closes the disclosure and must carry the pairing logic with the role vocabulary: a role
   vocabulary without pairing silently degrades every live take to `partial_imu`/`unanchored`.
   It is strictly better than `main`, whose export boundary is already open, so pausing here does
   not publish a half-closed boundary that is worse than today's.
2. **Wire documents, export freeze and registry.** Closed `/v1` transport documents, the
   validated and frozen `WristImuExportBlock`, typed canonical ids, and strict capture-registry
   entries. This is pure hardening; it rebases onto half 1 and changes no outward name.

Each half keeps its own tests; no test is trimmed or moved to make a count. The cost is two
reviews and one rebase over `settings.py`/`session_run.py`. The owner's alternative is to keep
one reviewed change, which is the current shape.

## Refs

Refs #16852. The downstream integration PR stays held until this lands: it builds on the old
vendor-named module.
