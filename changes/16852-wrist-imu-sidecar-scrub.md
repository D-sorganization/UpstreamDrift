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
- The sidecar's `hm.v1` stays the internal wire identity. `protocol_document` and `event_document`
  treat every response, event and health sensor as a closed document (exact field sets and
  shapes), so an unknown field or type fails closed, and rejected wire text goes only to the local
  diagnostics sink. A test asserts that a scrubbed export and a sidecar protocol record are
  different documents, not one type under two names.
- Settings errors carry field codes instead of values: `WristImuSettingsError(field, code)`
  always renders exactly `field: code`. The raw detail is appended to the opt-in local
  diagnostics sink and the underlying cause is suppressed, so enabling diagnostics cannot change
  one byte of the operator-visible message. Alias-file failures are `wrist_alias_file:
  unreadable|invalid_json|invalid_mapping`, plus `conflicting_entry` for contradicting map entries;
  `export_fields()` marks the detail as local-only.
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

## Reviewable Split

The change is one branch because the rename and the alias contract are coupled, not because no
safe intermediate state exists. A split is possible in this order, and neither half exposes
anything the other half has not already closed:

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
