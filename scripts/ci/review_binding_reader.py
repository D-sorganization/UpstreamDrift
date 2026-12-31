"""Read the exact-head review binding evidence for one pull request (UD #17124).

:func:`scripts.ci.review_binding.build_record` is pure: it judges a snapshot it
is handed. This module is the read-only half — it assembles that snapshot from
``gh api`` and prints the resulting record.

Read-only by construction: every command is a ``GET``, so the module cannot
dismiss, approve, label or comment. Two ways the evidence can lie are closed
here:

* pagination — commits and reviews are read with ``--paginate --slurp`` and
  every page is kept, so a review past the first hundred is never invisible;
* drift — the pull request is read before and after the collections and the two
  head SHAs must agree, so a push mid-read cannot mix an old head with new
  reviews.

An unreadable or moving pull request raises; it never degrades into a verdict.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.ci.review_binding import Json, ReviewBindingError, build_record

PER_PAGE = 100
Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]
_REPO_SLUG = re.compile(r"[^/\s]+/[^/\s]+")


class SnapshotReadError(RuntimeError):
    """``gh`` refused the read, or the pull request changed while being read."""


def _positive_int(value: object, name: str) -> int:
    """Return ``value`` as a positive ``int``.

    Postcondition: the result is ``> 0``; ``bool`` is rejected even though it is
    an ``int`` subclass.
    """
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _repo_slug(repo: object) -> str:
    """Return ``repo`` stripped to an ``owner/name`` slug.

    Postcondition: the result contains exactly one ``/`` and no whitespace.
    """
    if not isinstance(repo, str) or _REPO_SLUG.fullmatch(repo.strip()) is None:
        raise ValueError(f"repo must be an 'owner/name' slug, got {repo!r}")
    return repo.strip()


def _gh_json(runner: Runner, args: Sequence[str]) -> Any:
    """Run one read-only ``gh`` command and return its decoded stdout.

    Raises:
        SnapshotReadError: the command failed, printed nothing, or printed
            something that is not JSON.
    """
    proc = runner(["gh", *args])
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "no output"
        raise SnapshotReadError(f"gh {' '.join(args)} failed: {detail}")
    text = proc.stdout.strip()
    if not text:
        raise SnapshotReadError(f"gh {' '.join(args)} returned no payload")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise SnapshotReadError(f"gh {' '.join(args)} returned invalid JSON") from exc


def _pull(runner: Runner, repo: str, pr: int) -> Json:
    """Return the REST pull request payload for ``repo``#``pr``."""
    url = f"repos/{repo}/pulls/{pr}"
    payload = _gh_json(runner, ["api", url])
    if not isinstance(payload, dict):
        raise SnapshotReadError(f"{url} did not return an object")
    return payload


def _head_sha(pull: Json) -> str:
    """Return the head SHA of a pull request payload.

    Raises:
        SnapshotReadError: the payload carries no head SHA.
    """
    head = pull.get("head")
    sha = head.get("sha") if isinstance(head, dict) else None
    if not isinstance(sha, str) or not sha.strip():
        raise SnapshotReadError("the pull request payload has no head SHA")
    return sha.strip()


def _pages(runner: Runner, repo: str, pr: int, collection: str) -> list[Any]:
    """Return every row of one paginated collection, keeping every page.

    ``--slurp`` wraps the pages in an outer list, which keeps an empty page
    distinguishable from a malformed one.

    Raises:
        SnapshotReadError: the response is not a list of lists.
    """
    url = f"repos/{repo}/pulls/{pr}/{collection}?per_page={PER_PAGE}"
    payload = _gh_json(runner, ["api", url, "--paginate", "--slurp"])
    if not isinstance(payload, list):
        raise SnapshotReadError(f"{url} did not return a list of pages")
    rows: list[Any] = []
    for page in payload:
        if not isinstance(page, list):
            raise SnapshotReadError(f"{url} returned a page that is not a list")
        rows.extend(page)
    return rows


def _snapshot(runner: Runner, repo: str, pr: int) -> Json:
    """Return the evidence for an already-validated ``repo``#``pr``."""
    pull = _pull(runner, repo, pr)
    commits = _pages(runner, repo, pr, "commits")
    reviews = _pages(runner, repo, pr, "reviews")
    latest = _pull(runner, repo, pr)
    first, second = _head_sha(pull), _head_sha(latest)
    if first != second:
        raise SnapshotReadError(
            f"{repo}#{pr} head moved from {first} to {second} while the evidence "
            "was read; retry once the push settles"
        )
    return {"pull": pull, "commits": commits, "reviews": reviews}


def fetch_snapshot(runner: Runner, repo: str, pr: int) -> Json:
    """Return the REST evidence for ``repo``#``pr``, refusing a head that moves.

    Preconditions: ``repo`` is an ``owner/name`` slug and ``pr`` is a positive
    ``int``.
    Postcondition: the result holds the ``pull``, ``commits`` and ``reviews``
    payloads, and the ``pull`` read after the collections reports the same head
    SHA as the first read.

    Raises:
        ValueError: a precondition is violated.
        SnapshotReadError: ``gh`` refused, or the head moved between reads.
    """
    return _snapshot(runner, _repo_slug(repo), _positive_int(pr, "pr"))


def build_binding(
    runner: Runner,
    repo: str,
    pr: int,
    review_id: int,
    dispositions: Sequence[Mapping[str, Any]] = (),
) -> Json:
    """Read the evidence and return the binding record for ``review_id``.

    Precondition: ``repo`` is an ``owner/name`` slug, ``pr`` and ``review_id``
    are positive ``int``\\ s, and ``dispositions`` is the caller's answer for
    every earlier objection.
    Postcondition: the result is exactly ``build_record`` applied to the
    snapshot this call read; no GitHub mutation was performed.

    Raises:
        ValueError: a precondition is violated, or the evidence is malformed.
        SnapshotReadError: ``gh`` refused, or the head moved between reads.
    """
    slug, number = _repo_slug(repo), _positive_int(pr, "pr")
    snapshot = _snapshot(runner, slug, number)
    return build_record(
        snapshot,
        list(dispositions),
        repo=slug,
        pr=number,
        review_id=_positive_int(review_id, "review-id"),
    )


def _default_runner(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run one ``gh`` command with no shell, capturing text output."""
    return subprocess.run(list(args), capture_output=True, text=True, check=False)


def _load_dispositions(path: Path) -> object:
    """Return the parsed dispositions file.

    Raises:
        ValueError: the file cannot be read or is not JSON.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"--dispositions {path}: {exc}") from exc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="review-binding",
        description=(
            "Print the exact-head review binding record for one pull request. "
            "Read-only: it never approves, dismisses or merges."
        ),
    )
    parser.add_argument("--repo", required=True, help="owner/name of the repository")
    parser.add_argument("--pr", required=True, type=int, help="pull request number")
    parser.add_argument(
        "--review-id", required=True, type=int, help="id of the binding review"
    )
    parser.add_argument(
        "--dispositions",
        help="JSON file listing a disposition for every earlier objection",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, runner: Runner | None = None) -> int:
    """Print the record; return 0 when bound, 1 when not, 2 on a read failure.

    ``2`` is also the exit status of an argparse error, so a caller that cares
    reads the record from stdout rather than treating ``2`` as a verdict.
    """
    args = _parser().parse_args(argv)
    try:
        dispositions = (
            _load_dispositions(Path(args.dispositions)) if args.dispositions else []
        )
        record = build_binding(
            runner or _default_runner,
            args.repo,
            args.pr,
            args.review_id,
            dispositions,  # type: ignore[arg-type]
        )
    except (SnapshotReadError, ReviewBindingError, ValueError, OSError) as exc:
        print(f"review-binding: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0 if record["bound"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
