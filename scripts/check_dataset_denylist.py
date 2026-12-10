"""CI denylist gate (#16461): exit 1 if any changed path is denylisted."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REGISTRY_PATH = (
    _REPO_ROOT / "src" / "shared" / "python" / "dataset_tools" / "registry.py"
)


def _load_registry() -> ModuleType:
    """Load ``registry.py`` by file path, bypassing package ``__init__`` chains.

    CI checks out without the ``vendor/ud-tools`` submodule, so importing
    ``src.shared.python...`` triggers the seam redirect and fails. Loading
    the leaf module directly keeps this gate standalone (stdlib only).
    """
    spec = importlib.util.spec_from_file_location(
        "_dataset_registry_denylist", _REGISTRY_PATH
    )
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load registry module from {_REGISTRY_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


find_denylist_violations = _load_registry().find_denylist_violations


def _changed_paths() -> list[str]:
    """Return non-deleted paths changed on this branch relative to ``origin/main``."""
    out = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=d", "origin/main...HEAD"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        detail = out.stderr.strip() or out.stdout.strip() or f"exit {out.returncode}"
        raise RuntimeError(f"git diff failed: {detail}")
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    """Return 1 if any checked path is denylisted, 2 on git error, else 0."""
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        paths = args or _changed_paths()
    except RuntimeError as exc:
        print(f"Dataset denylist error: {exc}", file=sys.stderr)
        return 2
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
