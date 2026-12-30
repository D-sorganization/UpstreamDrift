"""Cargo cache policy for the Wave 1 canary (#17838)."""

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit
_WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
_RUST_CHANGE = "steps.rust-changes.outputs.has_changes == 'true'"


@pytest.mark.parametrize(
    ("workflow", "job", "guard"),
    [
        ("ci-standard", "unit-gate-rust-wheel", None),
        ("ci-standard", "rust-quality-gate", _RUST_CHANGE),
        ("ci-standard", "rust-quickstart", _RUST_CHANGE),
        (
            "ci-standard",
            "rust-wheel-parity",
            "steps.rust-wheel-parity-changes.outputs.has_changes == 'true'",
        ),
        ("maturin-movement-optimizer", "movement-optimizer-rust-parity", None),
    ],
)
def test_cargo_registry_only_saved_after_main_miss(
    workflow: str, job: str, guard: str | None
) -> None:
    """Keep path filters and reuse the pre-build key even if Cargo writes a lock."""
    path = _WORKFLOWS / f"{workflow}.yml"
    steps = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"][job]["steps"]
    caches = [s for s in steps if s.get("uses", "").startswith("actions/cache")]
    assert [s["uses"].split("@")[0] for s in caches] == [
        "actions/cache/restore",
        "actions/cache/save",
    ]
    restore, save = caches
    assert restore["uses"].split("@")[1] == save["uses"].split("@")[1]
    assert restore.get("if") == guard
    assert "hashFiles(" in restore["with"]["key"]
    assert restore["with"]["restore-keys"].strip()
    assert restore["with"]["path"].splitlines() == [
        "${{ env.CARGO_HOME }}/registry",
        "${{ env.CARGO_HOME }}/git",
    ]
    # The wheel builder must finish with its artifact upload (#16369).
    if job == "unit-gate-rust-wheel":
        assert steps[-3]["name"] == "Build upstream-physics Rust wheel"
        assert steps[-2] == save
        assert steps[-1]["name"] == "Upload upstream-physics Rust wheel"
    else:
        assert steps[-1] == save
    assert save["with"]["path"] == restore["with"]["path"]
    outputs = f"steps.{restore['id']}.outputs"
    assert save["with"]["key"] == "${{ " + outputs + ".cache-primary-key }}"
    assert save["if"] == (
        "github.ref == 'refs/heads/main' && "
        f"{outputs}.cache-primary-key != '' && {outputs}.cache-hit != 'true'"
    )
