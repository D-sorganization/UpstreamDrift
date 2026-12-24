"""Write the generated API vs PyQt6 vs web parity matrix (issue #17267).

Usage: python3 -m scripts.generate_api_parity_matrix --out-dir DIR
Report-only: the exit code does not depend on the number of PyQt6-only rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.config.api_parity_matrix import build_parity_matrix  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Write both files into ``--out-dir`` only, print a summary and return 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    out_dir: Path = parser.parse_args(argv).out_dir
    matrix = build_parity_matrix()
    payload = json.dumps(matrix.to_json_dict(), indent=2, ensure_ascii=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"json": f"{payload}\n", "md": matrix.render_markdown()}
    for suffix, text in files.items():
        name = f"api_parity_matrix.{suffix}"
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")
    summary = matrix.summary()
    counts = " ".join(f"{klass}={n}" for klass, n in summary["klass"].items())
    only = f"pyqt6_only_rows={summary['pyqt6_only_rows']}"
    print(f"API parity matrix: {summary['tiles']} tiles; {counts}; {only}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
