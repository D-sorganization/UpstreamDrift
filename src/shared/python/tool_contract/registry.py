"""The registry of tool contracts an API or a page can serve (Issue #17282).

Registration fails closed, so every contract held here belongs to a launcher
tile and no tool has two.
"""

from __future__ import annotations

from collections.abc import Iterable

from .contract import ToolContract, validate_against_manifest


def _launcher_tile_ids() -> frozenset[str]:
    """Return every tile id the launcher shows.

    ``known_tile_ids`` holds only the tiles in ``launcher_manifest.json``;
    tools such as the swing report package are tiles through ``models.yaml``.
    """
    # Deferred: the package must stay importable without the launcher's loader.
    from src.config.launcher_manifest_loader import LauncherManifest

    return frozenset(LauncherManifest.load().tile_ids)


class UnknownToolContractError(LookupError):
    """No contract is registered for the requested tool."""


class ToolContractRegistry:
    """Contracts by tool id; ``contracts`` are registered in turn."""

    def __init__(self, contracts: Iterable[ToolContract] = ()) -> None:
        self._tile_ids = _launcher_tile_ids()
        self._contracts: dict[str, ToolContract] = {}
        for contract in contracts:
            self.register(contract)

    def register(self, contract: ToolContract) -> None:
        """Add ``contract``.

        Raises:
            ValueError: its tool is not a launcher tile, or already has a
                contract. The registry is then unchanged.
        """
        validate_against_manifest(contract, self._tile_ids)
        if contract.tool_id in self._contracts:
            raise ValueError(f"tool_id {contract.tool_id!r} already has a contract")
        self._contracts[contract.tool_id] = contract

    def get(self, tool_id: str) -> ToolContract:
        """Return the contract of ``tool_id``.

        Raises:
            UnknownToolContractError: no contract is registered for it.
        """
        try:
            return self._contracts[tool_id]
        except KeyError:
            raise UnknownToolContractError(
                f"no tool contract for tool_id {tool_id!r}"
            ) from None

    def contracts(self) -> tuple[ToolContract, ...]:
        """Return every registered contract, sorted by tool id."""
        return tuple(self._contracts[key] for key in sorted(self._contracts))
