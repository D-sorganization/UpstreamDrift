"""CONTRIBUTING.md must document the vendor/ud-tools submodule setup (#16550).

``pip install -e .`` runs ``build_hooks.py``, which assembles the pinned Tools
packages from ``vendor/ud-tools``. A fresh clone has an empty submodule
directory, so the editable install fails unless the submodule is initialized
first.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONTRIBUTING = _REPO_ROOT / "CONTRIBUTING.md"
_SUBMODULE_COMMAND = "git submodule update --init --recursive vendor/ud-tools"


def _read() -> str:
    assert _CONTRIBUTING.is_file(), "CONTRIBUTING.md must exist"
    return _CONTRIBUTING.read_text(encoding="utf-8")


def test_contributing_documents_vendor_submodule_init() -> None:
    assert _SUBMODULE_COMMAND in _read(), (
        "CONTRIBUTING.md must tell contributors to initialize the pinned "
        f"Tools submodule with `{_SUBMODULE_COMMAND}` before installing."
    )


def test_submodule_init_precedes_editable_install() -> None:
    content = _read()
    submodule_index = content.find(_SUBMODULE_COMMAND)
    install_index = content.find('pip install -e ".[dev]"')
    assert submodule_index != -1 and install_index != -1
    assert submodule_index < install_index, (
        "The submodule init step must come before the editable install in the "
        "Development Setup instructions."
    )
