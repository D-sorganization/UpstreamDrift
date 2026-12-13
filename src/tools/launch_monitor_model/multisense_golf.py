"""Import MultiSenseGolf shot outcomes as a provenance-preserving session (#16344).

MultiSenseGolf (Oh et al., *Scientific Data* 2026) is a CC0 1.0 multimodal
golf-swing dataset on Harvard Dataverse (doi:10.7910/DVN/LCCLLW): 1,557 swings
from 24 participants. Its shot outcomes live in one small table,
``Documentation/Annotation Data.csv``; the per-swing HDF5 streams and videos
(tens of GB) are out of scope here and are never committed to this repository.

Contract
--------
* **Preconditions.** The header row must carry every channel in
  :data:`MULTISENSE_GOLF_COLUMN_MAP` with exactly the published unit. A
  channel published under another unit, or absent, raises ``ValueError``;
  units come only from the header, never from a profile default.
* **Cell semantics.** ``-`` is a missing measurement: the canonical value is
  NaN and ``status::<metric>`` is ``"missing"``. Directional angles are
  published as ``R 12.6`` / ``L 6.0`` and are stored right-positive. An
  unsigned non-zero direction (or a bare ``L``) cannot be signed without
  guessing, so it is NaN with status ``"unparseable"``. No cell is ever
  coerced to zero, and every raw cell is retained under ``source::<header>``.
* **Identity.** ``player`` is ``P<nn>``, ``session_id`` is
  ``multisense_golf-P<nn>``, and ``shot_id`` is a 20-hex digest of
  (dataset, participant, swing). A repeated (participant, swing) is rejected.
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from shared.python.launch_monitor.contract_v2 import (
    AnalysisContextV2,
    DatasetAuthorityV2,
    LaunchMonitorAnalysisResultV2,
    OrderEvidenceV2,
    PlayerIdentityV2,
    SessionIdentityV2,
    SourceFileReferenceV2,
    analyze_variables_v2,
)
from shared.python.launch_monitor.flexible_analysis import FlexibleAnalysisRequest
from shared.python.launch_monitor.schema import ImportedSession, ImportManifest

__all__ = [
    "MULTISENSE_GOLF_COLUMN_MAP",
    "MULTISENSE_GOLF_DATASET_ID",
    "MULTISENSE_GOLF_LICENSE",
    "MULTISENSE_GOLF_SOURCE_URI",
    "analyze_multisense_golf_session",
    "import_multisense_golf_annotations",
    "multisense_golf_analysis_context",
]

MULTISENSE_GOLF_DATASET_ID: Final = "multisense_golf"
MULTISENSE_GOLF_LICENSE: Final = "CC0-1.0"
MULTISENSE_GOLF_SOURCE_URI: Final = "https://doi.org/10.7910/DVN/LCCLLW"
_PUBLISHER: Final = "MultiSenseGolf"

# Published header -> (canonical metric, published unit).
MULTISENSE_GOLF_COLUMN_MAP: Final[dict[str, tuple[str, str]]] = {
    "Ball Speed (m/s)": ("ball_speed", "m/s"),
    "Club Speed (m/s)": ("club_speed", "m/s"),
    "Launch Angle (deg)": ("launch_angle", "deg"),
    "Horizontal Launch Angle (deg)": ("launch_direction", "deg"),
    "Clubface Angle (deg)": ("face_angle", "deg"),
    "Backspin (rpm)": ("back_spin", "rpm"),
    "Sidespin (rpm)": ("side_spin", "rpm"),
    "Carry Distance (m)": ("carry_distance", "m"),
    "Total Distance (m)": ("total_distance", "m"),
}
_DIRECTIONAL: Final = frozenset({"Horizontal Launch Angle (deg)"})
_PARTICIPANT: Final = "Participant Number"
_SWING: Final = "Swing Number"
_START_TIME: Final = "Swing Start Time (s)"
_REQUIRED: Final = (_PARTICIPANT, _SWING, _START_TIME, *MULTISENSE_GOLF_COLUMN_MAP)
_TO_SI: Final[dict[str, float]] = {
    "m/s": 1.0,
    "m": 1.0,
    "deg": math.pi / 180.0,
    "rpm": 2.0 * math.pi / 60.0,
}
_MISSING: Final = "-"
_DIRECTION_PATTERN: Final = re.compile(
    r"^([LR])\s*([0-9]+(?:\.[0-9]+)?)$", re.IGNORECASE
)
_HEADER_UNIT: Final = re.compile(r"^(.*?)\s*\(([^)]*)\)$")


def _label(header: str) -> str:
    match = _HEADER_UNIT.match(header)
    return match.group(1) if match else header


def _require_channels(headers: list[str]) -> None:
    """Fail closed on any absent channel or a channel published in another unit."""
    present = set(headers)
    by_label = {_label(header): header for header in headers}
    for required in _REQUIRED:
        if required in present:
            continue
        found = by_label.get(_label(required))
        if found is not None:
            raise ValueError(
                f"MultiSenseGolf unit mismatch: expected '{required}' but the "
                f"file publishes '{found}'"
            )
        raise ValueError(f"MultiSenseGolf annotations are missing '{required}'")


def _parse_cell(raw: str, *, directional: bool) -> tuple[float, str]:
    """Return ``(value, status)`` for one published cell, never inventing zero.

    A non-finite literal (``nan``, ``inf`` or a float overflow) is not a
    measurement: it is reported as unparseable rather than as a value.
    """
    text = raw.strip()
    if text in {"", _MISSING}:
        return math.nan, "missing"
    if directional:
        match = _DIRECTION_PATTERN.match(text)
        if match:
            sign = 1.0 if match.group(1).upper() == "R" else -1.0
            value = sign * float(match.group(2))
            if math.isfinite(value):
                return value, "reported"
            return math.nan, "unparseable"
    try:
        value = float(text)
    except ValueError:
        return math.nan, "unparseable"
    if not math.isfinite(value):
        return math.nan, "unparseable"
    if directional and value != 0.0:
        return math.nan, "unparseable"
    return value, "reported"


def _participant_label(raw: pd.Series) -> pd.Series:
    numbers = raw.str.strip().str.lstrip("Pp")
    if not numbers.str.fullmatch(r"[0-9]+").all():
        raise ValueError("Participant Number must be an integer or P<nn> label")
    return "P" + numbers.astype(int).map("{:02d}".format)


def _swing_label(raw: pd.Series) -> pd.Series:
    """Return the canonical integer swing labels; ``01`` and ``1`` are the same."""
    swings = raw.str.strip()
    if not swings.str.fullmatch(r"[0-9]+").all():
        raise ValueError("MultiSenseGolf Swing Number must be an integer")
    numbers = swings.astype(int)
    if (numbers < 1).any():
        raise ValueError("MultiSenseGolf Swing Number must be positive")
    return numbers.astype(str)


def _captured_at(raw: pd.Series) -> pd.Series:
    """Return UTC capture times from the published swing start seconds.

    ``Swing Start Time (s)`` is published as Unix epoch seconds. A blank,
    non-numeric or non-finite cell, a pre-1970 epoch, and a finite value beyond
    the representable timestamp range are all rejected with the column name --
    never coerced to ``NaT``, and never surfaced as a pandas ``OverflowError``.
    """
    seconds = pd.to_numeric(raw.str.strip(), errors="coerce")
    values = seconds.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"MultiSenseGolf '{_START_TIME}' must be a finite number")
    if (values < 0).any():
        raise ValueError(f"MultiSenseGolf '{_START_TIME}' must not be negative")
    try:
        return pd.to_datetime(seconds, unit="s", utc=True)
    except (OverflowError, ValueError) as exc:
        raise ValueError(
            f"MultiSenseGolf '{_START_TIME}' is outside the representable "
            "timestamp range"
        ) from exc


def _shot_id(player: str, swing: str) -> str:
    key = "\x1f".join((MULTISENSE_GOLF_DATASET_ID, player, swing))
    return hashlib.sha256(key.encode()).hexdigest()[:20]


def _identity_frame(raw: pd.DataFrame) -> pd.DataFrame:
    players = _participant_label(raw[_PARTICIPANT])
    swings = _swing_label(raw[_SWING])
    pairs = pd.Series(list(zip(players, swings, strict=True)))
    if pairs.duplicated().any():
        raise ValueError(
            "MultiSenseGolf annotations repeat a (participant, swing): "
            f"duplicate {sorted(set(pairs[pairs.duplicated()]))}"
        )
    captured_at = _captured_at(raw[_START_TIME])
    return pd.DataFrame(
        {
            "shot_id": [_shot_id(p, s) for p, s in zip(players, swings, strict=True)],
            "session_id": f"{MULTISENSE_GOLF_DATASET_ID}-" + players,
            "source_row": np.arange(2, len(raw) + 2),
            "monitor_vendor": _PUBLISHER,
            "monitor_model": "",
            "software_version": "",
            "captured_at": captured_at,
            "player": players,
            "dataset_id": MULTISENSE_GOLF_DATASET_ID,
            "observation_kind": "shot",
        }
    )


def _metric_frame(raw: pd.DataFrame) -> pd.DataFrame:
    columns: dict[str, object] = {}
    for header, (metric, unit) in MULTISENSE_GOLF_COLUMN_MAP.items():
        parsed = [
            _parse_cell(cell, directional=header in _DIRECTIONAL)
            for cell in raw[header]
        ]
        values = np.array([value for value, _ in parsed], dtype=float)
        columns[metric] = values * _TO_SI[unit]
        columns[f"status::{metric}"] = [status for _, status in parsed]
    return pd.DataFrame(columns, index=raw.index)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_multisense_golf_annotations(
    source: str | Path, *, session_name: str | None = None
) -> ImportedSession:
    """Import MultiSenseGolf ``Annotation Data.csv`` into canonical SI shots.

    Raises:
        ValueError: The file is missing or empty, a required channel is absent
            or published in a different unit, a participant label is not
            numeric, or a (participant, swing) pair is repeated.
    """
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"MultiSenseGolf annotation file does not exist: {path}")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    headers = [str(column) for column in raw.columns]
    _require_channels(headers)
    if raw.empty:
        raise ValueError(f"MultiSenseGolf annotation file has no rows: {path}")
    retained = raw.add_prefix("source::")
    shots = pd.concat([_identity_frame(raw), _metric_frame(raw), retained], axis=1)
    digest = _sha256(path)
    imported_at = datetime.now(UTC).isoformat()
    metrics = dict(MULTISENSE_GOLF_COLUMN_MAP.values())
    manifest = ImportManifest(
        source_path=str(path),
        file_sha256=digest,
        profile_id=MULTISENSE_GOLF_DATASET_ID,
        vendor=_PUBLISHER,
        imported_at=imported_at,
        row_count=len(shots),
        source_columns=tuple(headers),
        metric_sources={m: h for h, (m, _) in MULTISENSE_GOLF_COLUMN_MAP.items()},
        source_units=metrics,
        unit_evidence=dict.fromkeys(metrics, "column_header"),
    )
    return ImportedSession(
        session_id=f"{MULTISENSE_GOLF_DATASET_ID}-{digest[:16]}",
        name=session_name or path.stem,
        shots=shots.reset_index(drop=True),
        manifest=manifest,
        source_path=path,
        metadata={
            "imported_at": imported_at,
            "dataset_id": MULTISENSE_GOLF_DATASET_ID,
            "license": MULTISENSE_GOLF_LICENSE,
            "source_uri": MULTISENSE_GOLF_SOURCE_URI,
            "publisher": _PUBLISHER,
        },
    )


def multisense_golf_analysis_context(session: ImportedSession) -> AnalysisContextV2:
    """Return the v2 lineage context for a MultiSenseGolf session.

    Raises:
        ValueError: ``session`` was not produced by
            :func:`import_multisense_golf_annotations`.
    """
    if session.metadata.get("dataset_id") != MULTISENSE_GOLF_DATASET_ID:
        raise ValueError("session was not imported from MultiSenseGolf")
    manifest = session.manifest
    session_ids = tuple(sorted(session.shots["session_id"].astype(str).unique()))
    return AnalysisContextV2(
        authority=DatasetAuthorityV2(
            dataset_id=MULTISENSE_GOLF_DATASET_ID,
            repository=MULTISENSE_GOLF_SOURCE_URI,
            manifest_sha256=manifest.file_sha256,
        ),
        player_identity=PlayerIdentityV2(
            trust_level="pseudonymous_stable",
            identifier_column="player",
            evidence="MultiSenseGolf publishes stable P01-P24 participant labels.",
        ),
        session_identity=SessionIdentityV2(
            trust_level="source_reported",
            identifier_column="session_id",
            evidence="One session per published MultiSenseGolf participant.",
        ),
        order_evidence=OrderEvidenceV2(
            trust_level="source_reported",
            order_column="captured_at",
            order_kind="timestamp",
            unit="s",
            evidence=(
                "MultiSenseGolf publishes 'Swing Start Time (s)' for every swing."
            ),
        ),
        sources=(
            SourceFileReferenceV2(
                source_id=MULTISENSE_GOLF_DATASET_ID,
                file_sha256=manifest.file_sha256,
                session_ids=session_ids,
                source_uri=MULTISENSE_GOLF_SOURCE_URI,
                rights_status="public_redistributable",
            ),
        ),
        source_units=dict(manifest.source_units),
    )


def analyze_multisense_golf_session(
    session: ImportedSession,
    request: FlexibleAnalysisRequest,
) -> LaunchMonitorAnalysisResultV2:
    """Analyze one MultiSenseGolf session and return the v2 evidence envelope.

    The result carries the same ``dataset_id`` and source digest as
    :func:`multisense_golf_analysis_context`, so a downstream consumer can
    trace every backing record to the MultiSenseGolf annotation file.

    Raises:
        ValueError: ``session`` was not produced by
            :func:`import_multisense_golf_annotations`, or the analysis
            request asks for a column the session does not carry.
    """
    context = multisense_golf_analysis_context(session)
    return analyze_variables_v2(session.shots, request, context=context)
