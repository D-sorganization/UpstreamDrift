"""Rename-prep guards for #16383 (package root ``src`` -> ``upstream_drift``).

The rename waits for the post-v3.0-rc window and the freeze is still in effect
(no tag newer than ``v2.1.3``), so nothing here renames anything. It pins the two
facts measured from ``main`` that make a blind rename unsafe:

1. A text pass over import statements misses every module-identity *string*
   (``importlib`` arguments, ``sys.modules`` keys, dotted patch targets). Those
   resolve at run time, so a partial rewrite stays green and fails later.
2. The rename *target* name is not free: ``src/shared/python`` is a declared
   pytest ``pythonpath`` root, so ``upstream_drift`` already resolves as an
   unrelated package -- the duplicate identity #16383 must clear first.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.packaging.package_root_refs import (
    AUTO_REWRITABLE_FORMS,
    CURRENT_ROOT,
    DOTTED_OTHER_STR,
    DYNAMIC_IMPORT_STR,
    PATCH_TARGET_STR,
    SYS_MODULES_STR,
    TARGET_ROOT,
    rewrite_and_report,
    scan_python_source,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_REPO_ROOT = Path(__file__).resolve().parents[3]

# Measured claimant on the rename target. The pinned Tools tree has no
# ``upstream_drift`` package, so clearing it is an UpstreamDrift-side decision.
KNOWN_TARGET_CLAIM = "src/shared/python/upstream_drift/__init__.py"


def forms(source: str) -> set[str]:
    return {ref.form for ref in scan_python_source("sample.py", source)}


def rewrite(source: str) -> str:
    return rewrite_and_report("sample.py", source)[0]


@pytest.mark.parametrize(
    ("source", "form"),
    [
        ('importlib.import_module("src.engines.loaders")\n', DYNAMIC_IMPORT_STR),
        ('importlib.import_module("src")\n', DYNAMIC_IMPORT_STR),
        ('__import__("src.api.auth")\n', DYNAMIC_IMPORT_STR),
        ('importlib.util.find_spec("src.shared.theme")\n', DYNAMIC_IMPORT_STR),
        ('importlib.import_module(f"src.engines.{name}")\n', DYNAMIC_IMPORT_STR),
        ('sys.modules["src"] = pkg\n', SYS_MODULES_STR),
        ('sys.modules.pop("src.shared.python", None)\n', SYS_MODULES_STR),
        ('sys.modules.setdefault("src.shared", shared)\n', SYS_MODULES_STR),
        ('monkeypatch.setattr("src.api.Path.home", v)\n', PATCH_TARGET_STR),
        ('mock.patch("src.launchers.docker.secure_run")\n', PATCH_TARGET_STR),
        ('ALIAS = "src.shared.python"\n', DOTTED_OTHER_STR),
        ('expected = parts[0] == "src"\n', DOTTED_OTHER_STR),
        ('__module__ = "src.tools.model_explorer"\n', DOTTED_OTHER_STR),
    ],
)
def test_each_string_position_maps_to_one_form(source: str, form: str) -> None:
    assert forms(source) == {form}


def test_non_module_root_mentions_are_ignored() -> None:
    """Relative/foreign imports, attribute names and filesystem paths are not refs."""
    source = (
        "from .src import core\n"
        "from mysrc.api import x\n"
        'setattr(src.api, "secure_run", stub)\n'
        'p = "src/shared/python"\n'
    )
    assert forms(source) == set()
    assert len(scan_python_source("s.py", 'import_module(f"src.a{b}c")\n')) == 1


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('import_module("src.api")\n', 'import_module("upstream_drift.api")\n'),
        ('sys.modules["src"] = m\n', 'sys.modules["upstream_drift"] = m\n'),
        (
            'monkeypatch.setattr("src.a.b.c", v)\n',
            'monkeypatch.setattr("upstream_drift.a.b.c", v)\n',
        ),
        ('import_module(f"src.a{b}")\n', 'import_module(f"upstream_drift.a{b}")\n'),
        ("from src.api import x\n", "from src.api import x\n"),
        ('ALIAS = "src.shared.python"\n', 'ALIAS = "src.shared.python"\n'),
        ('hint = "the src.shared alias"\n', 'hint = "the src.shared alias"\n'),
    ],
)
def test_rewrite_changes_auto_forms_only(source: str, expected: str) -> None:
    assert rewrite(source) == expected


def test_rewrite_is_idempotent_and_byte_offset_safe() -> None:
    """AST columns are UTF-8 byte offsets, so a wide-character line must not shift them."""
    once = rewrite(
        "note = 'café 你好'\nimport_module('src.api')\nsys.modules['src'] = m\n"
    )
    assert once == (
        "note = 'café 你好'\nimport_module('upstream_drift.api')\n"
        "sys.modules['upstream_drift'] = m\n"
    )
    assert rewrite(once) == once


def test_rewrite_rejects_unparsable_source() -> None:
    with pytest.raises(SyntaxError):
        rewrite_and_report("broken.py", "def broken(\n")


@pytest.fixture(scope="module")
def tree_scan() -> dict[str, object]:
    """One pass over every tracked candidate, shared by the coverage assertions.

    Parsing ~680 files can brush the repo-wide 60s per-test timeout on a loaded
    xdist worker, so the consumer widens it explicitly.
    """
    proc = subprocess.run(  # noqa: S603 - fixed argv, read-only git query
        ["git", "grep", "-l", "-E", """["']src\\.""", "--", "*.py"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode in {0, 1}, proc.stderr
    counts: dict[str, int] = {}
    residual: list[str] = []
    rewritten_files = 0
    tracked = [ln for ln in proc.stdout.splitlines() if not ln.startswith("vendor/")]
    for rel in sorted(tracked):
        source = (_REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")
        try:
            found = scan_python_source(rel, source)
        except SyntaxError:
            # An unparsable candidate would silently shrink the measured scope.
            if not rel.startswith(("docs/", "examples/")):
                raise
            continue
        for ref in found:
            counts[ref.form] = counts.get(ref.form, 0) + 1
        if not any(ref.form in AUTO_REWRITABLE_FORMS for ref in found):
            continue
        result, left = rewrite_and_report(rel, source)
        residual.extend(f"{ref.path}:{ref.lineno} {ref.form}" for ref in left)
        if result == source:
            residual.append(f"{rel}: rewrite was a no-op despite auto sites")
            continue
        residual.extend(
            f"{rel}:{ref.lineno} {ref.form} survived the rewrite"
            for ref in scan_python_source(rel, result)
            if ref.form in AUTO_REWRITABLE_FORMS
        )
        rewritten_files += 1
    return {"counts": counts, "residual": residual, "rewritten": rewritten_files}


@pytest.mark.timeout(240)
def test_the_tree_gate_scans_every_candidate_and_clears_it(tree_scan: dict) -> None:
    """The hazard is measured, not assumed, and none of it survives the rewrite."""
    for form in (DYNAMIC_IMPORT_STR, SYS_MODULES_STR, PATCH_TARGET_STR):
        assert tree_scan["counts"].get(form, 0) > 0, f"no {form} sites; scanner is dead"
    assert tree_scan["rewritten"] > 50, tree_scan["rewritten"]
    residual = tree_scan["residual"]
    assert not residual, "unrewritten root strings:\n  " + "\n  ".join(residual[:40])


def _ensure_declared_pythonpath() -> None:
    """Restore the declared pytest ``pythonpath`` roots if a prior test moved them.

    ``pyproject.toml`` declares the repo root and ``src/shared/python`` as
    import roots; other tests legitimately rewire ``sys.path``, so resolution
    here must not depend on whatever order the shard ran in.
    """
    for root in (_REPO_ROOT, _REPO_ROOT / "src" / "shared" / "python"):
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    importlib.invalidate_caches()


def _resolved_origin(name: str) -> str:
    """Return the repository-relative file the interpreter resolves *name* from."""
    _ensure_declared_pythonpath()
    spec = importlib.util.find_spec(name)
    assert spec is not None and spec.origin is not None, f"{name} does not resolve"
    return Path(spec.origin).resolve().relative_to(_REPO_ROOT).as_posix()


def test_rename_target_name_is_already_claimed() -> None:
    """#16383 cannot rename onto a name another package already answers to.

    Pinned by resolved origin, so this goes red when a claimant appears *or* when
    the known one disappears without the ledger being updated.
    """
    assert _resolved_origin(CURRENT_ROOT) == "src/__init__.py", (
        "the probe is broken in this environment, which would make the target "
        "assertion below vacuous"
    )
    assert _resolved_origin(TARGET_ROOT) == KNOWN_TARGET_CLAIM, (
        f"{TARGET_ROOT} resolves somewhere other than {KNOWN_TARGET_CLAIM}; "
        "#16383 needs the claimant cleared, a different target root, and this "
        "ledger updated to match"
    )
