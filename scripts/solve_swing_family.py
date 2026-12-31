#!/usr/bin/env python3
"""Flexible-shaft solver process for `ud swing-family generate --solver`.

Reads one pending Swing Library record on stdin and writes one record to stdout.
UD_SWING_BASELINE_DIR holds one FlexibleBaseline archive per unretimed_ref_id.
If UD_SWING_RESULT_DIR is set, the solved bundle and the numbers behind each
outcome, including failures, are written there under the record ID.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.shared.python.swing_comparison.flexible_baseline import (  # noqa: E402
    FlexibleBaseline,
)
from src.shared.python.swing_comparison.flexible_solver import (  # noqa: E402
    FlexibleSwingSolver,
)
from src.shared.python.swing_comparison.swing_family import (  # noqa: E402
    SwingLibraryRecord,
)

_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _file(directory: str, name: str, suffix: str) -> Path:
    """Refuse IDs that could leave the directory."""
    if not _FILE_NAME.fullmatch(name):
        raise ValueError(f"{name!r} cannot be used as a file name")
    return Path(directory) / f"{name}{suffix}"


def main() -> int:
    row = SwingLibraryRecord.model_validate_json(sys.stdin.read())
    source = _file(os.environ["UD_SWING_BASELINE_DIR"], row.unretimed_ref_id, ".npz")
    case = FlexibleSwingSolver(FlexibleBaseline.load(source)).solve(row)
    results = os.environ.get("UD_SWING_RESULT_DIR")
    if results:
        Path(results).mkdir(parents=True, exist_ok=True)
        notes = _file(results, row.record_id, ".diagnostics.json")
        notes.write_text(json.dumps(case.diagnostics, indent=2), encoding="utf-8")
        if case.bundle is not None:
            bundle = _file(results, row.record_id, ".bundle.json")
            bundle.write_text(case.bundle.to_canonical_json(), encoding="utf-8")
    sys.stdout.write(case.record.to_canonical_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
