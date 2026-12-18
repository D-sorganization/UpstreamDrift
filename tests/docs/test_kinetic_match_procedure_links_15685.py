"""The kinetic-match procedure is linked from the pages #15685 K3 names.

K3: "How to get forces and torques for a new best match", linked from the
exporter README, the model-matching status page and the AGENTS.md lessons
(the lessons live in ``docs/development/agents.md``, which ``AGENTS.md``
points to). Each page must carry a relative Markdown link that resolves to
the procedure document, so the step is found from wherever a best match is
read about.
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCEDURE = REPO_ROOT / "docs" / "motion_pipeline" / "kinetic_match.md"
LINKING_PAGES = (
    REPO_ROOT / "src" / "tools" / "native_viewer_export" / "README.md",
    REPO_ROOT / "docs" / "development" / "model_matching" / "STATUS.md",
    REPO_ROOT / "docs" / "development" / "agents.md",
)
_LINK = re.compile(r"\[[^\]]+\]\(([^)\s#]+)(?:#[^)\s]*)?\)")


def _link_targets(page: Path) -> list[Path]:
    text = page.read_text(encoding="utf-8")
    return [
        (page.parent / target).resolve()
        for target in _LINK.findall(text)
        if "://" not in target
    ]


def test_the_procedure_document_exists() -> None:
    assert PROCEDURE.is_file()
    first = PROCEDURE.read_text(encoding="utf-8").splitlines()[0]
    assert first == "# Forces and Torques for a New Best Match"


@pytest.mark.parametrize(
    "page", LINKING_PAGES, ids=lambda p: str(p.relative_to(REPO_ROOT))
)
def test_page_links_to_the_kinetic_match_procedure(page: Path) -> None:
    assert page.is_file(), page
    assert PROCEDURE.resolve() in _link_targets(page), (
        f"{page.relative_to(REPO_ROOT)} has no relative link to "
        f"{PROCEDURE.relative_to(REPO_ROOT)}"
    )


def test_agents_md_points_to_the_lessons_page() -> None:
    """The lessons page is where AGENTS.md sends lessons, so K3's link holds."""
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "docs/development/agents.md" in agents
