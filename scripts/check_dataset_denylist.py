"""CI denylist gate for dataset payloads (issue #16461).

Fails (exit 1) when any listed path matches the shared denylist in
``src.shared.python.dataset_tools.registry`` (archives / opaque binary
dumps that must never land in git). With no paths, checks the files
changed against ``origin/main`` via ``git diff``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.shared.python.dataset_tools.registry import find_denylist_violations


def _changed_paths() -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--name-only", "origin/main...HEAD"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        # Fall back to the working tree (local pre-push use).
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return [line[3:].strip() for line in out.stdout.splitlines() if line.strip()]
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    paths = args or _changed_paths()
    violations = find_denylist_violations(paths)
    if violations:
        print("Dataset denylist violation(s) (#16461):")
        for path in violations:
            print(f"  {path}")
        return 1
    print(f"Dataset denylist clean ({len(paths)} path(s) checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
