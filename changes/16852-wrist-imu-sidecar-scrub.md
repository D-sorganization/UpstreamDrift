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
- `AdvancedLabelCatalog.__init__` re-checks the private-token deny-list over every entry field, so
  a hand-built catalog cannot bypass the rule that the JSON loader applies to raw file text.
- The operator alias map rejects a blank wrist label and reports invalid JSON as a typed
  `WristImuSettingsError` instead of a bare decoder error.
- Known limits of the scrub guard, documented rather than claimed away: it is a substring scan,
  so separator variants, percent-encoding, Unicode normalisation and split string literals pass
  it, and it does not stop a repository name in free text. It is a regression tripwire, not a
  general de-identification guarantee.
- `HmClient` becomes `WristImuClient`, and the test fixtures lose the `hm` abbreviation. The
  manifest's `api_schema` value stays `hm.v1`: it is the sidecar's own wire schema id, carried by
  its responses, and records which API produced the data; a comment at the constant says so.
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

## Refs

Refs #16852. The downstream integration PR stays held until this lands: it builds on the old
vendor-named module.
