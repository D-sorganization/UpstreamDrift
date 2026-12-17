"""Settings for ``record --hackmotion``: every number comes from the JSON file.

The file is ``src/config/capture_rig_hackmotion.json``. Every check raises
explicitly (never ``assert``), so the contracts still hold under ``python -O``.
A malformed file names itself and the bad field; it never escapes as a bare
``KeyError``.
"""

from __future__ import annotations

import ipaddress
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HACKMOTION_SETTINGS_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "capture_rig_hackmotion.json"
)
SCHEMA_VERSION = "capture-rig-hackmotion/1"
_MAX_PORT = 65535  # TCP port field width (RFC 793), not a tunable


@dataclass(frozen=True)
class TapSettings:
    """The prompted tap-detection window and its timing uncertainty."""

    window_s: float
    max_pair_gap_s: float
    timing_uncertainty_s: float


@dataclass(frozen=True)
class HackmotionSettings:
    """Validated ``--hackmotion`` settings (see the JSON file for each basis)."""

    host: str
    port: int
    sidecar_module: str
    diagnostics_path: str
    token_bytes: int
    min_token_chars: int
    startup_timeout_s: float
    http_timeout_s: float
    ready_poll_s: float
    watchdog_poll_s: float
    shutdown_grace_s: float
    expected_wrists: tuple[str, ...]
    present_lights: frozenset[str]
    summary_max_lines: int
    tap: TapSettings

    @property
    def base_url(self) -> str:
        """HTTP origin of the sidecar API."""
        return f"http://{self.host}:{self.port}"

    @property
    def events_url(self) -> str:
        """WebSocket URL of the sidecar event stream."""
        return f"ws://{self.host}:{self.port}/v1/events"

    @property
    def diagnostics_url(self) -> str:
        """Read-only diagnostics page; it never carries the token."""
        return f"{self.base_url}{self.diagnostics_path}"


def _field(container: object, key: str, where: str) -> Any:
    if not isinstance(container, dict):
        raise TypeError(
            f"{where} must be a JSON object, got {type(container).__name__}"
        )
    if key not in container:
        raise ValueError(f"{where}: missing required field {key!r}")
    return container[key]


def _positive(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return float(value)


def _count(value: object, name: str, high: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 1 or (high is not None and value > high):
        raise ValueError(f"{name} must be >= 1 and <= {high}, got {value}")
    return value


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a non-empty string")
    return value


def _distinct(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise TypeError(f"{name} must be a list of strings")
    if not value or len(set(value)) != len(value):
        raise ValueError(f"{name} must be non-empty and distinct, got {value}")
    return tuple(value)


def _loopback(value: object) -> str:
    host = _text(value, "host")
    if not ipaddress.ip_address(host).is_loopback:
        raise ValueError(f"host must be a loopback address, got {host!r}")
    return host


def _tap(raw: object, where: str) -> TapSettings:
    at = f"{where}: tap"
    return TapSettings(
        window_s=_positive(_field(raw, "window_s", at), "window_s"),
        max_pair_gap_s=_positive(_field(raw, "max_pair_gap_s", at), "max_pair_gap_s"),
        timing_uncertainty_s=_positive(
            _field(raw, "timing_uncertainty_s", at), "timing_uncertainty_s"
        ),
    )


def load_hackmotion_settings(
    path: Path = HACKMOTION_SETTINGS_PATH,
) -> HackmotionSettings:
    """Load and validate the ``--hackmotion`` settings.

    Raises:
        TypeError: A field has the wrong type, or the file is not a JSON object.
        ValueError: A field is missing or out of range, or the schema differs.
    """
    where = Path(path).name
    raw = json.loads(Path(path).read_text(encoding="utf-8"))

    def positive(name: str) -> float:
        return _positive(_field(raw, name, where), name)

    if _field(raw, "schema_version", where) != SCHEMA_VERSION:
        raise ValueError(f"{where}: schema_version must be {SCHEMA_VERSION!r}")
    min_chars = _count(_field(raw, "min_token_chars", where), "min_token_chars")
    token_bytes = _count(_field(raw, "token_bytes", where), "token_bytes")
    if math.ceil(token_bytes * 4 / 3) < min_chars:
        raise ValueError(f"token_bytes {token_bytes} cannot yield {min_chars} chars")
    path_text = _text(_field(raw, "diagnostics_path", where), "diagnostics_path")
    if not path_text.startswith("/"):
        raise ValueError(f"diagnostics_path must start with '/', got {path_text!r}")
    return HackmotionSettings(
        host=_loopback(_field(raw, "host", where)),
        port=_count(_field(raw, "port", where), "port", _MAX_PORT),
        sidecar_module=_text(_field(raw, "sidecar_module", where), "sidecar_module"),
        diagnostics_path=path_text,
        token_bytes=token_bytes,
        min_token_chars=min_chars,
        startup_timeout_s=positive("startup_timeout_s"),
        http_timeout_s=positive("http_timeout_s"),
        ready_poll_s=positive("ready_poll_s"),
        watchdog_poll_s=positive("watchdog_poll_s"),
        shutdown_grace_s=positive("shutdown_grace_s"),
        expected_wrists=_distinct(
            _field(raw, "expected_wrists", where), "expected_wrists"
        ),
        present_lights=frozenset(
            _distinct(_field(raw, "present_lights", where), "present_lights")
        ),
        summary_max_lines=_count(
            _field(raw, "summary_max_lines", where), "summary_max_lines"
        ),
        tap=_tap(_field(raw, "tap", where), where),
    )
