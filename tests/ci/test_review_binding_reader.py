"""Reader tests for the exact-head review binding record (UD #17124).

Offline: :class:`FakeGh` replays ``gh api`` payloads shaped like the REST
responses, so no test reaches GitHub and every test is read-only by construction.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from scripts.ci import review_binding, review_binding_reader

pytestmark = pytest.mark.unit

REPO = "D-sorganization/UpstreamDrift"
PR = 16993
OLD_HEAD = "2" * 40
HEAD = "1" * 40
MOVED_HEAD = "3" * 40
AUTHOR = "d-sorgcodexagent[bot]"
REVIEWER = "d-sorgclaudeagent[bot]"
OBJECTOR = "d-sorggeneralagent[bot]"
BLOCKER_ID = 101
BINDING_ID = 202


def _review(
    review_id: int, login: str, state: str, sha: str, submitted: str
) -> dict[str, Any]:
    return {
        "id": review_id,
        "user": {"login": login},
        "state": state,
        "commit_id": sha,
        "submitted_at": submitted,
    }


def _commit(sha: str, login: str | None, committed: str) -> dict[str, Any]:
    user = None if login is None else {"login": login}
    return {
        "sha": sha,
        "author": user,
        "committer": user,
        "commit": {"committer": {"date": committed}},
    }


def _pull(head: str = HEAD, commits: int = 2) -> dict[str, Any]:
    return {
        "number": PR,
        "commits": commits,
        "user": {"login": AUTHOR},
        "head": {"sha": head},
        "base": {"repo": {"full_name": REPO}},
    }


def _commits() -> list[dict[str, Any]]:
    return [
        _commit(OLD_HEAD, AUTHOR, "2026-12-21T07:04:17Z"),
        _commit(HEAD, AUTHOR, "2026-12-21T23:21:10Z"),
    ]


def _reviews() -> list[dict[str, Any]]:
    return [
        _review(
            BLOCKER_ID,
            OBJECTOR,
            "CHANGES_REQUESTED",
            OLD_HEAD,
            "2026-12-21T07:25:25Z",
        ),
        _review(BINDING_ID, REVIEWER, "APPROVED", HEAD, "2026-12-22T13:24:55Z"),
    ]


def _disposition() -> dict[str, Any]:
    return {
        "review_id": BLOCKER_ID,
        "disposition": "resolved",
        "rationale": "Fleet pin restored; ci-standard.yml is not in the diff.",
        "disposed_by": REVIEWER,
    }


@dataclass
class FakeGh:
    """Replay ``gh api`` payloads and record every command issued."""

    pulls: list[dict[str, Any]]
    commits: list[Any]
    reviews: list[Any]
    calls: list[list[str]] = field(default_factory=list)
    returncode: int = 0

    def __call__(self, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(args))
        if self.returncode != 0:
            return subprocess.CompletedProcess(
                list(args), self.returncode, "", "gh: Resource not accessible"
            )
        url = args[2]
        if "/commits?" in url:
            payload: Any = self.commits
        elif "/reviews?" in url:
            payload = self.reviews
        else:
            payload = self.pulls.pop(0)
        return subprocess.CompletedProcess(list(args), 0, json.dumps(payload), "")


@pytest.fixture
def gh() -> FakeGh:
    return FakeGh(pulls=[_pull(), _pull()], commits=[_commits()], reviews=[_reviews()])


def _binding(gh: FakeGh, review_id: int = BINDING_ID) -> dict[str, Any]:
    return review_binding_reader.build_binding(
        gh, REPO, PR, review_id, [_disposition()]
    )


def test_reader_binds_the_independent_approval(gh) -> None:
    record = _binding(gh)

    assert record["bound"] is True
    assert record["reasons"] == []
    assert (record["repository"], record["pull_request"]) == (REPO, PR)
    assert record["review"]["id"] == BINDING_ID
    assert record["head"]["sha"] == HEAD
    assert record["objections"][0]["disposition"]["disposition"] == "resolved"


def test_reader_requests_paginated_commits_and_reviews(gh) -> None:
    _binding(gh)

    urls = [call[2] for call in gh.calls]
    for collection in ("commits", "reviews"):
        url = f"repos/{REPO}/pulls/{PR}/{collection}?per_page=100"
        assert url in urls
        flags = gh.calls[urls.index(url)]
        assert "--paginate" in flags
        assert "--slurp" in flags


def test_reader_flattens_every_page(gh) -> None:
    gh.reviews = [[_reviews()[0]], [_reviews()[1]]]

    record = _binding(gh)

    assert [item["review_id"] for item in record["objections"]] == [BLOCKER_ID]
    assert record["bound"] is True


def test_reader_rejects_a_head_that_moves_mid_read(gh) -> None:
    gh.pulls = [_pull(), _pull(head=MOVED_HEAD)]

    with pytest.raises(review_binding_reader.SnapshotReadError, match="moved"):
        _binding(gh)


def test_reader_does_not_paper_over_a_truncated_commit_list(gh) -> None:
    gh.pulls = [_pull(commits=3), _pull(commits=3)]

    with pytest.raises(review_binding.ReviewBindingError, match="incomplete"):
        _binding(gh)


def test_reader_fails_closed_when_gh_refuses(gh) -> None:
    gh.returncode = 1

    with pytest.raises(review_binding_reader.SnapshotReadError):
        _binding(gh)


@pytest.mark.parametrize(
    ("repo", "pr", "review_id"),
    [
        ("UpstreamDrift", PR, BINDING_ID),
        (REPO, "16993", BINDING_ID),
        (REPO, PR, "202"),
    ],
)
def test_reader_requires_a_well_formed_target(gh, repo, pr, review_id) -> None:
    with pytest.raises(ValueError) as raised:
        review_binding_reader.build_binding(gh, repo, pr, review_id, [])

    assert type(raised.value) is ValueError


def test_cli_reads_dispositions_from_a_file_and_exits_zero(
    gh, tmp_path, capsys
) -> None:
    path = Path(tmp_path, "dispositions.json")
    path.write_text(json.dumps([_disposition()]), encoding="utf-8")

    code = review_binding_reader.main(
        [
            "--repo",
            REPO,
            "--pr",
            str(PR),
            "--review-id",
            str(BINDING_ID),
            "--dispositions",
            str(path),
        ],
        runner=gh,
    )

    record = json.loads(capsys.readouterr().out)
    assert code == 0
    assert record["bound"] is True
    assert record["schema"] == review_binding.SCHEMA


def test_cli_exits_one_when_the_record_does_not_bind(gh, capsys) -> None:
    code = review_binding_reader.main(
        ["--repo", REPO, "--pr", str(PR), "--review-id", str(BINDING_ID)],
        runner=gh,
    )

    record = json.loads(capsys.readouterr().out)
    assert code == 1
    assert record["bound"] is False
    assert record["reasons"] == [
        {
            "code": "undisposed-objection",
            "detail": f"review {BLOCKER_ID} by {OBJECTOR} has no explicit disposition",
        }
    ]


def test_cli_rejects_an_unreadable_dispositions_file(gh, tmp_path, capsys) -> None:
    path = Path(tmp_path, "dispositions.json")
    path.write_text("{not json", encoding="utf-8")

    code = review_binding_reader.main(
        [
            "--repo",
            REPO,
            "--pr",
            str(PR),
            "--review-id",
            str(BINDING_ID),
            "--dispositions",
            str(path),
        ],
        runner=gh,
    )

    assert code == 2
    assert "--dispositions" in capsys.readouterr().err


def test_cli_exits_two_on_a_read_failure(gh, capsys) -> None:
    gh.returncode = 1

    code = review_binding_reader.main(
        ["--repo", REPO, "--pr", str(PR), "--review-id", str(BINDING_ID)],
        runner=gh,
    )

    assert code == 2
    assert "Resource not accessible" in capsys.readouterr().err
