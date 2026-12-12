"""Contract checks for the root ``CITATION.cff`` (UpstreamDrift #16550)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CITATION_PATH = _REPO_ROOT / "CITATION.cff"


def _citation() -> dict[str, Any]:
    assert _CITATION_PATH.is_file(), (
        "CITATION.cff must exist at the repository root so GitHub can render "
        "a 'Cite this repository' entry and users have a machine-readable "
        "citation (#16550)."
    )
    data = yaml.safe_load(_CITATION_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "CITATION.cff must be a YAML mapping"
    return data


def test_citation_declares_cff_version() -> None:
    assert _citation().get("cff-version") == "1.2.0"


def test_citation_declares_software_type_and_message() -> None:
    data = _citation()
    assert data.get("type") == "software"
    assert isinstance(data.get("message"), str) and data["message"].strip()


def test_citation_names_the_project() -> None:
    title = _citation().get("title")
    assert isinstance(title, str) and "UpstreamDrift" in title


def test_citation_authors_are_complete() -> None:
    authors = _citation().get("authors")
    assert isinstance(authors, list) and authors, (
        "CITATION.cff must list at least one author"
    )
    for author in authors:
        assert isinstance(author, dict), f"Malformed author entry: {author!r}"
        has_person_name = author.get("family-names") and author.get("given-names")
        has_entity_name = author.get("name")
        assert has_person_name or has_entity_name, (
            f"Author entry needs family-names/given-names or name: {author!r}"
        )


def test_citation_is_allowlisted_at_repo_root() -> None:
    import json

    allowlist = json.loads(
        (_REPO_ROOT / "scripts" / "config" / "root_allowlist.json").read_text(
            encoding="utf-8"
        )
    )
    assert "CITATION.cff" in allowlist["entries"], (
        "CITATION.cff must be listed in scripts/config/root_allowlist.json "
        "or the root-clutter and docs-governance gates fail (#16565)."
    )
    clutter_src = (_REPO_ROOT / "scripts" / "check_root_clutter.py").read_text(
        encoding="utf-8"
    )
    assert '"CITATION.cff"' in clutter_src, (
        "CITATION.cff must be in scripts/check_root_clutter.py ALLOWLIST "
        "or the repo-structure-gates root-clutter check fails (#16565)."
    )


def test_citation_matches_project_metadata() -> None:
    with open(_REPO_ROOT / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)["project"]

    data = _citation()
    assert data.get("license") == project["license"]["text"]
    assert data.get("repository-code") == project["urls"]["Repository"]
