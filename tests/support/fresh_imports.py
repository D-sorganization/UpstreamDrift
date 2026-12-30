"""Which modules an import loads in a fresh interpreter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def modules_loaded_by(module: str, prefixes: tuple[str, ...]) -> list[str]:
    """Import *module* in a clean interpreter.

    Returns:
        The sorted names of the loaded modules that start with one of *prefixes*.
    """
    probe = (
        "import importlib, json, sys\n"
        f"importlib.import_module({module!r})\n"
        "print(json.dumps(sorted(\n"
        f"    m for m in sys.modules if m.startswith({prefixes!r})\n"
        ")))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])
