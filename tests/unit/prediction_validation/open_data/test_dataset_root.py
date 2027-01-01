"""The MultiSenseGolf root is resolved explicitly and never inside the repo."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.shared.python.data_io.path_utils import get_repo_root
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.open_data.dataset_root import (
    DatasetRootError,
    require_external_root,
    resolve_multisense_root,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

ENV_VAR = "MULTISENSE_GOLF_ROOT"


def test_unset_variable_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    with pytest.raises(DatasetRootError, match=ENV_VAR):
        resolve_multisense_root()


def test_missing_path_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "absent"))
    with pytest.raises(DatasetRootError, match="directory"):
        resolve_multisense_root()


def test_file_instead_of_directory_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "file.txt"
    target.write_text("x", encoding="utf-8")
    monkeypatch.setenv(ENV_VAR, str(target))
    with pytest.raises(DatasetRootError, match="directory"):
        resolve_multisense_root()


@pytest.mark.parametrize("relative", [".", "src"])
def test_root_inside_repository_is_refused(
    monkeypatch: pytest.MonkeyPatch, relative: str
) -> None:
    monkeypatch.setenv(ENV_VAR, str(get_repo_root() / relative))
    with pytest.raises(DatasetRootError, match="outside"):
        resolve_multisense_root()


def test_root_containing_repository_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_VAR, str(get_repo_root().parent))
    with pytest.raises(DatasetRootError, match="contain"):
        resolve_multisense_root()


def test_symlink_into_repository_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    link = tmp_path / "link"
    link.symlink_to(get_repo_root() / "src", target_is_directory=True)
    monkeypatch.setenv(ENV_VAR, str(link))
    with pytest.raises(DatasetRootError, match="outside"):
        resolve_multisense_root()


def test_url_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_VAR, "https://example.invalid/data")
    with pytest.raises(DatasetRootError):
        resolve_multisense_root()


def test_external_directory_resolves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    assert resolve_multisense_root() == tmp_path.resolve()


def test_refusal_is_a_contract_error() -> None:
    assert issubclass(DatasetRootError, ContractError)
    with pytest.raises(DatasetRootError):
        require_external_root(get_repo_root())
