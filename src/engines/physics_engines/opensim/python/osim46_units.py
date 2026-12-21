"""One reading of the OpenSim ``inDegrees`` table header (#16346).

OpenSim writes rotational coordinates in degrees when a motion table's header
says ``inDegrees=yes`` and in radians when it says ``inDegrees=no``. Every
reader in this engine resolves that header here, so the same file cannot be
degrees to one consumer and radians to another. The module never imports
``opensim``, and its checks raise explicitly, so they hold under ``python -O``.
"""

from __future__ import annotations

from typing import Protocol

from src.engines.physics_engines.opensim.python.osim46_plugin_contract import (
    OpenSim46ContractError,
)

IN_DEGREES_KEY = "inDegrees"
_FLAGS = {"yes": True, "no": False}


class OpenSimUnitHeaderError(OpenSim46ContractError):
    """Raised when a table does not say which angle unit it holds."""


class TableMetadata(Protocol):
    """The metadata accessors of ``opensim.TimeSeriesTable`` used here."""

    def hasTableMetaDataKey(self, key: str) -> bool:  # noqa: N802
        """Return whether the table carries the metadata ``key``."""

    def getTableMetaDataAsString(self, key: str) -> str:  # noqa: N802
        """Return the metadata value stored under ``key``."""


def table_in_degrees(table: TableMetadata, *, default: bool | None = None) -> bool:
    """Return whether the rotational columns of ``table`` are in degrees.

    The header value is matched ignoring case and surrounding whitespace.
    ``default`` is the caller's documented unit for a table without the header;
    with ``None`` the header is mandatory.

    Raises:
        OpenSimUnitHeaderError: (a ``ValueError``) if the header is neither
            ``yes`` nor ``no``, or is absent and ``default`` is ``None``.
    """
    if not table.hasTableMetaDataKey(IN_DEGREES_KEY):
        if default is None:
            raise OpenSimUnitHeaderError(f"table has no {IN_DEGREES_KEY} header")
        return default
    raw = str(table.getTableMetaDataAsString(IN_DEGREES_KEY))
    flag = _FLAGS.get(raw.strip().lower())
    if flag is None:
        raise OpenSimUnitHeaderError(
            f"{IN_DEGREES_KEY} must be 'yes' or 'no', got {raw!r}", raw
        )
    return flag
