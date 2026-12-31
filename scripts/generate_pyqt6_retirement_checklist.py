"""Generate the per-tool PyQt6 retirement checklist (issue #17323).

Usage: python3 -m scripts.generate_pyqt6_retirement_checklist [--check]
``--check`` exits 1, without writing, when the committed checklist is stale.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config.pyqt6_retirement import build_checklist  # noqa: E402

CHECKLIST_PATH = REPO_ROOT / "docs" / "operations" / "pyqt6-retirement-checklist.md"


def main(argv: list[str] | None = None) -> int:
    """Write the checklist, or compare it with ``--check``; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify, do not write")
    rendered = build_checklist().render_markdown()
    if parser.parse_args(argv).check:
        exists = CHECKLIST_PATH.exists()
        fresh = exists and CHECKLIST_PATH.read_text(encoding="utf-8") == rendered
        print(f"{'OK' if fresh else 'STALE'}: {CHECKLIST_PATH.name}")
        return 0 if fresh else 1
    CHECKLIST_PATH.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"Wrote {CHECKLIST_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
