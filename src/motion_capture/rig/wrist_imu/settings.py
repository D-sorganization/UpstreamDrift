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
# Operator-owned alias map, outside this repository: {"role": "reported name"}.
ALIASES_ENV_VAR = "UPSTREAMDRIFT_CAPTURE_RIG_WRIST_ALIASES"
# Explicitly local diagnostics file; its lines may carry the app's raw names.
LOCAL_DIAGNOSTICS_ENV_VAR = "UPSTREAMDRIFT_CAPTURE_RIG_LOCAL_DIAGNOSTICS"
# Export-safe wrist roles. Every outward document (manifest block, notice,
# exception text) may name only these; an operator's display label or the app's
# hardware name stays local (``wrist_aliases``, local diagnostics).
WRIST_ROLES: tuple[str, ...] = ("wrist_lead", "wrist_trail")
EXPORTABLE_ROLES = frozenset(WRIST_ROLES)
# Field code for the operator alias file; its local basename is never a message.
ALIAS_FILE_FIELD = "wrist_alias_file"
_MAX_PORT = 65535  # TCP port field width (RFC 793), not a tunable


class WristImuSettingsError(ValueError):
    """The wrist-IMU settings or the operator alias map violate their contract.

    The message is always ``field: code``. ``detail`` is handed straight to the
    opt-in local diagnostics sink and is never stored on the instance: an
    exception is logged and serialised by things outside this package, so a
    public attribute holding raw settings text would be a quiet export of the
    operator's configuration. Neither the detail nor a chained cause is part of
    an exported record, and enabling diagnostics changes no byte of the message.
    """

    def __init__(self, field: str, code: str, detail: str | None = None) -> None:
        self.field = field
        self.code = code
        super().__init__(f"{field}: {code}")
        if detail:
            note_local(f"{field}: {code}: {detail}")

    def export_fields(self) -> dict[str, str]:
        """The allowlisted fields for any shareable record (never the detail)."""
        return {
            "field": self.field,
            "code": self.code,
            "detail_location": "local_diagnostics_only",
        }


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

    def __post_init__(self) -> None:
        """Every constructed value, not only a loaded one, is export-safe.

        The loader is not the only way to build a settings object
        (``dataclasses.replace`` in tests and callers is another), so the role
        vocabulary and the alias keys are invariants of the type itself.
        """
        _require_export_roles(self.expected_wrists, "expected_wrists")
        for role, alias in self.wrist_aliases:
            if role not in self.expected_wrists:
                raise ValueError("wrist_aliases names a role outside expected_wrists")
            if not isinstance(alias, str) or not alias:
                raise ValueError("wrist_aliases entries must be non-empty strings")

    @property
    def aliases_by_label(self) -> dict[str, str]:
        """The operator's role → app sensor name map, as a plain dict."""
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
    """A non-empty list of distinct non-blank strings.

    The messages never echo ``value``: this also validates operator text, and
    an echoed entry could carry a private identifier into a public log.
    """
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise TypeError(f"{name} must be a list of strings")
    if not value or len(set(value)) != len(value):
        raise ValueError(f"{name} must be non-empty and distinct")
    if any(not v.strip() for v in value):
        raise ValueError(f"{name} entries must be non-blank strings")
    return tuple(value)


def _require_export_roles(values: tuple[str, ...], name: str) -> None:
    """Every name that can leave the machine must be an export-safe role."""
    if not values or len(set(values)) != len(values):
        raise ValueError(f"{name} must be non-empty and distinct")
    unknown = sum(1 for v in values if v not in EXPORTABLE_ROLES)
    if unknown:
        plural = "y" if unknown == 1 else "ies"
        raise ValueError(
            f"{name} must name export-safe wrist roles {list(WRIST_ROLES)}; "
            f"refused {unknown} unknown entr{plural}"
        )


def _roles(value: object, name: str) -> tuple[str, ...]:
    roles = _distinct(value, name)
    _require_export_roles(roles, name)
    return roles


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
    """Validate an operator alias map: every role known, every name distinct.

    Messages name the field and the rule, never the entry: the reported name is
    the app's hardware name and the key may be operator text.
    """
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
                f"{where}: wrist_aliases names a role outside expected_wrists"
            )
        pairs.append((label, alias))
    aliases = [alias for _, alias in pairs]
    if len(set(aliases)) != len(aliases):
        raise ValueError(f"{where}: wrist_aliases maps two wrists to one sensor name")
    return tuple(pairs)


def _merge_aliases(
    base: tuple[tuple[str, str], ...],
    extra: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str], ...]:
    """The operator file's entries, refusing to silently override the settings."""
    merged = dict(base)
    for label, alias in extra:
        if merged.get(label, alias) != alias:
            raise WristImuSettingsError(ALIAS_FILE_FIELD, "conflicting_entry")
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


def note_local(text: str, path: Path | None = None) -> None:
    """Append one line to a local diagnostics file; no sink failure escapes.

    The sink is optional evidence written on the way to a refusal, so it may not
    decide what the caller receives: an unusable path, an unwritable file or a
    rejected path string all end with the line simply not being written. The
    caught family is what the file API raises for those cases — :class:`OSError`
    for the device, permissions and encoding-less I/O, :class:`ValueError` for a
    path or text the OS and codec refuse (``UnicodeError`` is a ``ValueError``).
    A programming error in a caller is not in that family and still propagates.

    Args:
        text: The line to append. May name the app's raw sensor text.
        path: The sink to write to, defaulting to the one named by
            :data:`LOCAL_DIAGNOSTICS_ENV_VAR` (no sink: return silently).
    """
    try:
        sink = local_diagnostics_path() if path is None else path
        if sink is None:
            return
        with sink.open("a", encoding="utf-8") as handle:
            handle.write(f"{text}\n")
    except (OSError, ValueError):
        return


def _alias_file_error(code: str, exc: Exception) -> WristImuSettingsError:
    """A field-coded error whose full detail is local-diagnostics only."""
    return WristImuSettingsError(ALIAS_FILE_FIELD, code, f"{type(exc).__name__}: {exc}")


def _read_aliases(path: Path, labels: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """The operator alias map, read without naming the local file outward.

    Every failure is a field code (``wrist_alias_file: <code>``). The local
    basename and the chained parser or I/O error are kept only when the local
    diagnostics sink is enabled; otherwise the chain is suppressed entirely.
    """
    text: str | None = None
    failure: Exception | None = None
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        failure = exc
    if failure is not None:
        raise _alias_file_error("unreadable", failure) from None

    raw: object = None
    try:
        raw = json.loads("" if text is None else text)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        failure = exc
    if failure is not None:
        raise _alias_file_error("invalid_json", failure) from None

    try:
        return _aliases(raw, labels, ALIAS_FILE_FIELD)
    except (TypeError, ValueError) as exc:
        failure = exc
    raise _alias_file_error("invalid_mapping", failure) from None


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
    expected_wrists = _roles(_field(raw, "expected_wrists", where), "expected_wrists")
    wrist_aliases = _aliases(raw.get("wrist_aliases"), expected_wrists, where)
    if aliases_path is not None:
        wrist_aliases = _merge_aliases(
            wrist_aliases,
            _read_aliases(aliases_path, expected_wrists),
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
