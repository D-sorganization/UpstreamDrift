---
issue: 16382
summary: "Skip out-of-scope PEP 376 RECORD rows before parsing their hash/size columns, so a faithful v3.0-rc bundle whose RECORD lists installer-generated ../../Scripts/*.exe entries with empty fields is not rejected (refs PR #16898)"
dl_state: "in_review"
next_step: "Re-run the release gates on draft PR #16898 after the out-of-scope RECORD fix"
branch: "gemini/v3-rc-relocation-provenance-16382"
---

`_collect_record_provenance` discarded rows that resolve above `site-packages`
only after validating their digest and size, so `../../Scripts/pip.exe,,` — legal
per PEP 376 for installer-generated files — raised `INVALID_RECORD_DIGEST`. Those
rows carry no provenance duty once skipped; the script executable stays enforced
from the disk side as an `UNTRACKED_NATIVE_BINARY` unless `RELEASE_MANIFEST.json`
accounts for it.
