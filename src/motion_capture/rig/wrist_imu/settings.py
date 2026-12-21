"""Settings for ``record --wrist-imu``: every number comes from the JSON file.

The file is ``src/config/capture_rig_wrist_imu.json``. Every check raises
explicitly (never ``assert``), so the contracts still hold under ``python -O``.
A malformed file names itself and the bad field; it never escapes as a bare
``KeyError``.

The app's sensor names are not spelled out in this public tree. When they differ
from ``expected_wrists`` the operator supplies an explicit alias map, either as
``wrist_aliases`` in the settings file or as a JSON object named by
:data:`ALIASES_ENV_VAR`; the rig never pairs wrists by report order.
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.shared.python._contracts_validators import require_mapping_field

WRIST_IMU_SETTINGS_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "capture_rig_wrist_imu.json"
)
SCHEMA_VERSION = "capture-rig-wrist-imu/1"
# Operator-owned alias map, outside this repository: {"label": "reported name"}.
ALIASES_ENV_VAR = "UPSTREAMDRIFT_CAPTURE_RIG_WRIST_ALIASES"
# Explicitly local diagnostics file; its lines may carry the app's raw names.
LOCAL_DIAGNOSTICS_ENV_VAR = "UPSTREAMDRIFT_CAPTURE_RIG_LOCAL_DIAGNOSTICS"
_MAX_PORT = 65535  # TCP port field width (RFC 793), not a tunable


class WristImuSettingsError(ValueError):
    """The wrist-IMU settings or the operator alias map violate their contract."""


@dataclass(frozen=True)
class TapSettings:
    """The prompted tap-detection window and its timing uncertainty."""

    window_s: float
    max_pair_gap_s: float
    timing_uncertainty_s: float


@dataclass(frozen=True)
class WristImuSettings:
    """Validated ``--wrist-imu`` settings (see the JSON file for each basis)."""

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
    wrist_aliases: tuple[tuple[str, str], ...] = ()

    @property
    def aliases_by_label(self) -> dict[str, str]:
        """The operator's label → app sensor name map, as a plain dict."""
        return dict(self.wrist_aliases)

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
    """Return ``container[key]``, naming ``where`` when the object or key is bad."""
    return require_mapping_field(container, key, where)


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
    if any(not v.strip() for v in value):
        raise ValueError(f"{name} entries must be non-empty strings, got {value}")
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


def _aliases(
    value: object, labels: tuple[str, ...], where: str
) -> tuple[tuple[str, str], ...]:
    """Validate an operator alias map: every label known, every name distinct."""
    if value is None:
        return ()
    if not isinstance(value, dict):
        raise TypeError(f"{where}: wrist_aliases must be a JSON object")
    pairs: list[tuple[str, str]] = []
    for label, alias in value.items():
        if not isinstance(label, str) or not isinstance(alias, str) or not alias:
            raise TypeError(f"{where}: wrist_aliases entries must be non-empty strings")
        if label not in labels:
            raise ValueError(
                f"{where}: wrist_aliases names {label!r}, which is not one of "
                f"expected_wrists {list(labels)}"
            )
        pairs.append((label, alias))
    aliases = [alias for _, alias in pairs]
    if len(set(aliases)) != len(aliases):
        raise ValueError(f"{where}: wrist_aliases maps two wrists to one sensor name")
    return tuple(pairs)


def _merge_aliases(
    base: tuple[tuple[str, str], ...],
    extra: tuple[tuple[str, str], ...],
    where: str,
) -> tuple[tuple[str, str], ...]:
    """The operator file's entries, refusing to silently override the settings."""
    merged = dict(base)
    for label, alias in extra:
        if merged.get(label, alias) != alias:
            raise ValueError(
                f"{where}: wrist_aliases for {label!r} contradicts the settings file"
            )
        merged[label] = alias
    return tuple(merged.items())


def operator_aliases_path(env: Mapping[str, str] | None = None) -> Path | None:
    """The operator-owned alias map file named by the environment, if any."""
    raw = (os.environ if env is None else env).get(ALIASES_ENV_VAR, "").strip()
    return Path(raw) if raw else None


def local_diagnostics_path(env: Mapping[str, str] | None = None) -> Path | None:
    """The opt-in local diagnostics file named by the environment, if any."""
    raw = (
        (os.environ if env is None else env).get(LOCAL_DIAGNOSTICS_ENV_VAR, "").strip()
    )
    return Path(raw) if raw else None


def _read_aliases(path: Path, labels: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    where = Path(path).name
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise WristImuSettingsError(
            f"{where}: cannot read the wrist alias map ({exc.strerror})"
        ) from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise WristImuSettingsError(
            f"{where}: the wrist alias map is not valid JSON ({exc})"
        ) from exc
    return _aliases(raw, labels, where)


def load_wrist_imu_settings(
    path: Path = WRIST_IMU_SETTINGS_PATH,
    aliases_path: Path | None = None,
) -> WristImuSettings:
    """Load and validate the ``--wrist-imu`` settings.

    Args:
        path: The settings JSON file.
        aliases_path: An operator-owned alias map merged over ``wrist_aliases``.

    Raises:
        TypeError: A field has the wrong type, or the file is not a JSON object.
        ValueError: A field is missing or out of range, the schema differs, or
            the alias map conflicts with the settings.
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
    expected_wrists = _distinct(
        _field(raw, "expected_wrists", where), "expected_wrists"
    )
    wrist_aliases = _aliases(raw.get("wrist_aliases"), expected_wrists, where)
    if aliases_path is not None:
        wrist_aliases = _merge_aliases(
            wrist_aliases,
            _read_aliases(aliases_path, expected_wrists),
            f"{where} + {Path(aliases_path).name}",
        )
    return WristImuSettings(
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
        expected_wrists=expected_wrists,
        present_lights=frozenset(
            _distinct(_field(raw, "present_lights", where), "present_lights")
        ),
        summary_max_lines=_count(
            _field(raw, "summary_max_lines", where), "summary_max_lines"
        ),
        tap=_tap(_field(raw, "tap", where), where),
        wrist_aliases=wrist_aliases,
    )
