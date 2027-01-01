"""Synthetic tests for the two-club reproducibility harness (#18347)."""

import json
from pathlib import Path

import pytest

from scripts import tour_report_package as package

pytestmark = pytest.mark.unit


@pytest.fixture
def pair_request(tmp_path, monkeypatch):
    monkeypatch.setattr(package, "_provenance", lambda: {"commit": "a" * 40})
    clubs: dict[str, dict[str, str]] = {}
    for club in ("driver", "7iron"):
        clubs[club] = {}
        for kind in ("bundle", "results", "config"):
            path = tmp_path / f"{club}.{kind}"
            path.write_text("synthetic", encoding="utf-8")
            clubs[club][kind] = str(path)
    path = tmp_path / "pair_request.json"
    path.write_text(json.dumps({"schema_version": 1, "clubs": clubs}))
    return path


def render(args):
    """A deterministic fixture at the existing package CLI boundary."""
    root = Path(args[args.index("--out") + 1])
    root.mkdir(parents=True)
    (root / "synthetic.txt").write_text("synthetic")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "jobs": [
                    {"key": "fixture", "status": "done", "outputs": ["synthetic.txt"]}
                ]
            }
        )
    )


def test_two_fresh_builds_match_and_record_inputs(pair_request, tmp_path, monkeypatch):
    calls = []

    def run(args):
        calls.append(args)
        render(args)

    monkeypatch.setattr(package, "_run_package", run)
    result = package.build_pair(pair_request, tmp_path / "out", verify=True)
    assert len(calls) == 4
    assert result["reproduction"] == "byte_identical"
    assert result["code"]["commit"] == "a" * 40
    assert set(result["inputs"]) == {"driver", "7iron"}
    assert result["acceptance"] == "visual_review_pending"
    saved = json.loads((tmp_path / "out" / "pair_manifest.json").read_text())
    assert saved == result


@pytest.mark.parametrize("status", ["blocked", "unavailable", "failed", "planned"])
def test_incomplete_manifest_cannot_succeed(
    pair_request, tmp_path, monkeypatch, status
):
    def run(args):
        render(args)
        root = Path(args[args.index("--out") + 1])
        (root / "manifest.json").write_text(
            json.dumps({"jobs": [{"key": "fixture", "status": status, "outputs": []}]})
        )

    monkeypatch.setattr(package, "_run_package", run)
    with pytest.raises(ValueError, match="incomplete"):
        package.build_pair(pair_request, tmp_path / "out")
    assert not (tmp_path / "out" / "pair_manifest.json").exists()


def test_nondeterministic_output_fails(pair_request, tmp_path, monkeypatch):
    count = 0

    def run(args):
        nonlocal count
        render(args)
        count += 1
        root = Path(args[args.index("--out") + 1])
        (root / "synthetic.txt").write_text(str(count))

    monkeypatch.setattr(package, "_run_package", run)
    with pytest.raises(ValueError, match="reproduction"):
        package.build_pair(pair_request, tmp_path / "out", verify=True)


def test_inputs_preflight_before_any_render(pair_request, tmp_path, monkeypatch):
    data = json.loads(pair_request.read_text())
    Path(data["clubs"]["7iron"]["results"]).unlink()
    monkeypatch.setattr(package, "_run_package", lambda _: pytest.fail("rendered"))
    with pytest.raises(ValueError, match="input"):
        package.build_pair(pair_request, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_output_cannot_be_in_checkout(pair_request, monkeypatch):
    monkeypatch.setattr(package, "_run_package", lambda _: pytest.fail("rendered"))
    with pytest.raises(ValueError, match="outside"):
        package.build_pair(pair_request, package.REPO / "output")


def test_existing_output_is_never_reused(pair_request, tmp_path):
    with pytest.raises(ValueError, match="exists"):
        package.build_pair(pair_request, tmp_path)


@pytest.mark.parametrize("bad", [{}, [], {"schema_version": True, "clubs": {}}])
def test_invalid_request_writes_nothing(pair_request, tmp_path, bad):
    pair_request.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="schema_version"):
        package.build_pair(pair_request, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_input_changes_prevent_publication(pair_request, tmp_path, monkeypatch):
    def run(args):
        render(args)
        Path(args[args.index("--results") + 1]).write_text("changed synthetic input")

    monkeypatch.setattr(package, "_run_package", run)
    with pytest.raises(ValueError, match="changed"):
        package.build_pair(pair_request, tmp_path / "out")
    assert not (tmp_path / "out" / "pair_manifest.json").exists()


def test_request_changes_prevent_publication(pair_request, tmp_path, monkeypatch):
    def run(args):
        render(args)
        pair_request.write_text("{}")

    monkeypatch.setattr(package, "_run_package", run)
    with pytest.raises(ValueError, match="changed"):
        package.build_pair(pair_request, tmp_path / "out")


def test_escaping_artifact_is_rejected(tmp_path):
    root = tmp_path / "package"
    root.mkdir()
    (tmp_path / "outside.txt").write_text("synthetic")
    (root / "manifest.json").write_text(
        json.dumps({"jobs": [{"status": "done", "outputs": ["../outside.txt"]}]})
    )
    with pytest.raises(ValueError, match="escaping"):
        package._artifacts(root)
