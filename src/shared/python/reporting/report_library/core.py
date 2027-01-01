"""Headless report-library core (#18326 WP1, parity order #18328).

One operation surface (:func:`dispatch`) over one versioned request/result
schema. CLI/API/MCP/GUI clients are thin callers of this module; no feature
logic lives in a client. WP1 ships the core, its schemas, and the CLI;
API/MCP adapters are the next ordered step of #18328 and consume
``dispatch`` unchanged. The GUI render-request preset schema (#18327) is
not defined here.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import jsonschema

from . import renderers
from .registry import FeatureEntry, UnknownFeatureError, get_feature, list_features

SCHEMA_VERSION = "1.0.0"
# Draft pin for #18229: bump only when that contract lands a version.
REPORT_DATA_CONTRACT_VERSION = "0.1.0-draft"
OPERATIONS = (
    "list_features",
    "validate_options",
    "build",
    "verify",
    "status",
    "read_ledger",
)
_SCHEMA_DIR = Path(__file__).resolve().parents[5] / "schemas"
_MAX_DEPTH = 32
_GENESIS = "0" * 64
_FORBIDDEN_KEYS = {"player_name", "name", "capture_path", "path"}
# Registry data-product name -> artifact filename written by _render.
_PRODUCT_FILES = {
    "chart_svg": "chart.svg",
    "chart_csv": "chart.csv",
    "chart_data": "chart.json",
}


class ReportLibraryError(ValueError):
    """Base for typed report-library errors."""


class ReportLibrarySchemaError(ReportLibraryError):
    """A document violates a versioned schema or input contract."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = tuple(violations)
        super().__init__("; ".join(self.violations))


class ConsentRequiredError(ReportLibraryError):
    """A build was attempted without a granted consent record."""


class ImmutablePackageError(ReportLibraryError):
    """A different build targeted an existing immutable package directory."""


class LedgerError(ReportLibraryError):
    """The append-only ledger fails schema or hash-chain validation."""


class VarianceToleranceError(ReportLibraryError):
    """Run-twice renders differ beyond the registry validator tolerance."""

    def __init__(
        self,
        message: str,
        *,
        max_abs_diff: float = math.inf,
        tolerance_absolute: float | None = None,
    ) -> None:
        self.max_abs_diff = max_abs_diff
        self.tolerance_absolute = tolerance_absolute
        super().__init__(message)


@cache
def _validator(name: str) -> jsonschema.Draft202012Validator:
    schema = json.loads((_SCHEMA_DIR / name).read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(
        schema, format_checker=jsonschema.FormatChecker()
    )


def _canonical(doc: Any) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_json(node: Any, path: str = "$", depth: int = 0) -> None:
    """Reject non-JSON extensions, bool-as-number, non-finite, deep nesting."""
    if depth > _MAX_DEPTH:
        raise ReportLibrarySchemaError([f"{path}: nested too deeply"])
    if type(node) is dict:
        for key, value in node.items():
            if type(key) is not str:
                raise ReportLibrarySchemaError([f"{path}: expected string keys"])
            if key in _FORBIDDEN_KEYS:
                raise ReportLibrarySchemaError([f"{path}/{key}: forbidden key"])
            _check_json(value, f"{path}/{key}", depth + 1)
    elif type(node) is list:
        for i, item in enumerate(node):
            _check_json(item, f"{path}/{i}", depth + 1)
    elif type(node) is str or node is None or type(node) is bool:
        return
    elif type(node) in (int, float):
        if isinstance(node, bool) or not _finite(node):
            raise ReportLibrarySchemaError([f"{path}: expected a finite number"])
    else:
        raise ReportLibrarySchemaError([f"{path}: expected a JSON value"])


def _finite(value: int | float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _schema_errors(name: str, doc: Any) -> list[str]:
    return [
        f"{'/'.join(str(p) for p in e.absolute_path) or '$'}: {e.message[:200]}"
        for e in sorted(
            _validator(name).iter_errors(doc), key=lambda e: list(map(str, e.path))
        )
    ]


def _validate_document(name: str, doc: Any) -> None:
    _check_json(doc)
    errors = _schema_errors(name, doc)
    if errors:
        raise ReportLibrarySchemaError(errors)


def _relative(base: Path, rel: str) -> Path:
    """Resolve ``rel`` under ``base``; reject absolute or escaping paths."""
    if type(rel) is not str or not rel or Path(rel).is_absolute():
        raise ReportLibrarySchemaError([f"path {rel!r}: expected a relative path"])
    target = (base / rel).resolve()
    if target != base.resolve() and base.resolve() not in target.parents:
        raise ReportLibrarySchemaError([f"path {rel!r}: escapes base directory"])
    return target


def validate_options(
    feature_id: str, options: Mapping[str, Any] | None
) -> dict[str, str]:
    """Validate options against the registry entry; return with defaults."""
    entry = get_feature(feature_id)
    given = dict(options or {})
    allowed = entry.options_map()
    errors = [f"options/{key}: unknown option" for key in given if key not in allowed]
    resolved: dict[str, str] = {}
    for name, spec in allowed.items():
        value = given.get(name, spec.default)
        if type(value) is not str or value not in spec.allowed:
            errors.append(f"options/{name}: {value!r} not in {list(spec.allowed)}")
        else:
            resolved[name] = value
    if errors:
        raise ReportLibrarySchemaError(errors)
    return resolved


def _check_consent(request: Mapping[str, Any]) -> dict[str, Any]:
    consent = request.get("consent_record")
    if not isinstance(consent, dict) or consent.get("granted") is not True:
        raise ConsentRequiredError("build requires a granted consent record")
    return consent


def _check_channel(name: str, channel: Any, entry: FeatureEntry) -> dict[str, Any]:
    if not isinstance(channel, dict):
        raise ReportLibrarySchemaError([f"inputs/{name}: expected an object"])
    time_s, values = channel.get("time_s"), channel.get("values")
    if (
        not isinstance(time_s, list)
        or not isinstance(values, list)
        or len(time_s) != len(values)
        or len(time_s) < 2
    ):
        raise ReportLibrarySchemaError(
            [f"inputs/{name}: time_s/values must be equal-length lists of >= 2"]
        )
    if any(type(t) is bool or not _finite(t) for t in time_s) or any(
        type(v) is bool or not _finite(v) for v in values
    ):
        raise ReportLibrarySchemaError([f"inputs/{name}: non-finite or bool value"])
    if any(b <= a for a, b in zip(time_s, time_s[1:], strict=False)):
        raise ReportLibrarySchemaError([f"inputs/{name}.time_s: must increase"])
    return channel


def _render(
    entry: FeatureEntry, channel: Mapping[str, Any], options: Mapping[str, str]
) -> dict[str, bytes]:
    size = options.get("size", "standard")
    return {
        "chart.svg": renderers.render_svg(channel["time_s"], channel["values"], size),
        "chart.csv": renderers.render_csv(channel["time_s"], channel["values"]),
        "chart.json": renderers.render_chart_data(channel, size),
    }


def _max_abs_diff(a: bytes, b: bytes) -> float:
    """Max absolute cell difference over every CSV column of every row.

    Every numeric cell in both renders must be finite, even when the two
    renders are byte-identical: ``nan``/``inf`` output is not reproducible
    evidence, and ``max`` over a NaN difference would silently discard it.
    """
    rows_a = [line.split(",") for line in a.decode().strip().splitlines()]
    rows_b = [line.split(",") for line in b.decode().strip().splitlines()]
    if len(rows_a) != len(rows_b) or any(
        len(row_a) != len(row_b) for row_a, row_b in zip(rows_a, rows_b, strict=True)
    ):
        raise VarianceToleranceError("run-twice CSV products differ structurally")
    if rows_a and rows_a[0] != rows_b[0]:
        raise VarianceToleranceError("run-twice CSV products differ structurally")
    diffs: list[float] = []
    for row_a, row_b in zip(rows_a[1:], rows_b[1:], strict=True):
        for x, y in zip(row_a, row_b, strict=True):
            value_a, value_b = float(x), float(y)
            if not _finite(value_a) or not _finite(value_b):
                raise VarianceToleranceError(
                    "run-twice CSV products contain a non-finite cell"
                )
            diff = abs(value_a - value_b)
            if not _finite(diff):
                raise VarianceToleranceError(
                    "run-twice CSV products contain a non-finite difference"
                )
            diffs.append(diff)
    return max(diffs, default=0.0)


def _run_twice_variance(
    first: Mapping[str, bytes], second: Mapping[str, bytes], tolerance: float
) -> float:
    """Enforce run-twice reproducibility; return the CSV max_abs_diff.

    Preconditions: ``tolerance`` is a finite, non-negative, non-bool number.
    Postconditions: raises VarianceToleranceError (writing nothing is the
    caller's job, and callers check before writing) when any non-CSV product
    differs byte-for-byte, or the CSV diff over all columns exceeds tolerance.
    """
    if type(tolerance) is bool or not _finite(tolerance) or tolerance < 0:
        raise ReportLibrarySchemaError(
            ["validator/tolerance_absolute: expected a finite number >= 0"]
        )
    if set(first) != set(second):
        raise VarianceToleranceError(
            "run-twice products differ in artifact names",
            tolerance_absolute=tolerance,
        )
    csv_diff = 0.0
    for name in sorted(first):
        if name.endswith(".csv"):
            try:
                diff = _max_abs_diff(first[name], second[name])
            except VarianceToleranceError:
                raise
            except (ValueError, UnicodeDecodeError) as exc:
                raise VarianceToleranceError(
                    f"run-twice {name} is not comparable numeric CSV: {exc}",
                    tolerance_absolute=tolerance,
                ) from exc
            csv_diff = max(csv_diff, diff)
        elif first[name] != second[name]:
            raise VarianceToleranceError(
                f"run-twice {name} differs byte-for-byte, so the package is "
                "not reproducible",
                max_abs_diff=math.inf,
                tolerance_absolute=tolerance,
            )
    if csv_diff > tolerance:
        raise VarianceToleranceError(
            f"run-twice max_abs_diff {csv_diff!r} exceeds tolerance {tolerance!r}",
            max_abs_diff=csv_diff,
            tolerance_absolute=tolerance,
        )
    return csv_diff


def _load_ledger(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    prev = _GENESIS
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            raise LedgerError(f"ledger line {i}: blank line")
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LedgerError(f"ledger line {i}: invalid JSON") from exc
        errors = _schema_errors("report-ledger-entry-v1.json", entry)
        if errors:
            raise LedgerError(f"ledger line {i}: {errors[0]}")
        body = {k: v for k, v in entry.items() if k != "entry_hash"}
        if entry.get("seq") != i - 1 or entry.get("prev_hash") != prev:
            raise LedgerError(f"ledger line {i}: broken hash chain")
        if entry.get("entry_hash") != _sha256(_canonical(body)):
            raise LedgerError(f"ledger line {i}: entry_hash mismatch")
        prev = entry["entry_hash"]
        entries.append(entry)
    return entries


def read_ledger(path: Path) -> list[dict[str, Any]]:
    """Ledger entries after schema and hash-chain validation."""
    return _load_ledger(path)


def _append_ledger(path: Path, entry: dict[str, Any]) -> None:
    entries = _load_ledger(path)
    entry = dict(
        entry,
        seq=len(entries),
        prev_hash=entries[-1]["entry_hash"] if entries else _GENESIS,
    )
    entry["entry_hash"] = _sha256(_canonical(entry))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def _prepare_build(request: Mapping[str, Any], base_dir: Path) -> dict[str, Any]:
    """Validate a build request and compute its build key and paths."""
    consent = _check_consent(request)
    _validate_document("report-library-request-v1.json", dict(request))
    if request.get("operation") != "build":
        raise ReportLibrarySchemaError(["operation: expected 'build'"])
    entry = get_feature(request["feature_id"])
    options = validate_options(entry.feature_id, request.get("options") or {})
    inputs = request["inputs"]
    missing = [name for name in entry.inputs if name not in inputs]
    extra = [name for name in inputs if name not in entry.inputs]
    if missing or extra:
        raise ReportLibrarySchemaError([f"inputs: missing {missing} extra {extra}"])
    channel = _check_channel(entry.inputs[0], inputs[entry.inputs[0]], entry)
    inputs_sha = _sha256(_canonical({entry.inputs[0]: channel}))
    build_key_doc = {
        "feature_id": entry.feature_id,
        "feature_version": entry.version,
        "renderer": entry.renderer,
        "inputs_sha256": inputs_sha,
        "options": options,
        "report_data_contract_version": REPORT_DATA_CONTRACT_VERSION,
        "schema_version": SCHEMA_VERSION,
    }
    build_key = _sha256(_canonical(build_key_doc))
    package_id = f"pkg_{build_key[:16]}"
    package_dir = _relative(base_dir, request["package_dir"])
    ledger_path = _relative(base_dir, request["ledger_path"])
    return {
        "consent": consent,
        "entry": entry,
        "options": options,
        "channel": channel,
        "inputs_sha": inputs_sha,
        "build_key": build_key,
        "package_id": package_id,
        "package_dir": package_dir,
        "ledger_path": ledger_path,
    }


def build_package(request: Mapping[str, Any], *, base_dir: Path) -> dict[str, Any]:
    """Build (or cache-hit) one wrapped chart lane package.

    Preconditions: granted consent record; synthetic inputs only.
    Postconditions: a cache hit writes nothing (no package files, no ledger
    append); a fresh build writes the package once and appends one ledger
    entry; a conflicting build into the same directory raises; a run-twice
    variance beyond the registry tolerance raises VarianceToleranceError
    and writes nothing (no package directory, no ledger entry).
    """
    plan = _prepare_build(request, base_dir)
    consent, entry = plan["consent"], plan["entry"]
    options, channel = plan["options"], plan["channel"]
    inputs_sha, build_key = plan["inputs_sha"], plan["build_key"]
    package_id = plan["package_id"]
    package_dir, ledger_path = plan["package_dir"], plan["ledger_path"]
    manifest_path = package_dir / "manifest.json"

    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("build_key") == build_key:
            check = verify_package(
                base_dir, request["package_dir"], request["ledger_path"]
            )
            if check["valid"]:
                return {
                    "status": "cache_hit",
                    "package_id": package_id,
                    "build_key": build_key,
                    "manifest_sha256": _sha256(manifest_path.read_bytes()),
                    "run_twice_max_abs_diff": existing["run_twice_variance"][
                        "max_abs_diff"
                    ],
                }
        raise ImmutablePackageError(
            f"package {request['package_dir']!r} already exists with a different build"
        )

    first = _render(entry, channel, options)
    second = _render(entry, channel, options)
    tolerance = entry.validator.tolerance_absolute
    # Raises VarianceToleranceError before anything is written when the
    # renders are not reproducible within the registry tolerance.
    variance = _run_twice_variance(first, second, tolerance)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "report_data_contract_version": REPORT_DATA_CONTRACT_VERSION,
        "package_id": package_id,
        "build_key": build_key,
        "feature_id": entry.feature_id,
        "feature_version": entry.version,
        "renderer": entry.renderer,
        "inputs_sha256": inputs_sha,
        "options": options,
        "consent_id": consent["consent_id"],
        "artifacts": {name: _sha256(data) for name, data in sorted(first.items())},
        "run_twice_variance": {
            "max_abs_diff": variance,
            "tolerance_absolute": tolerance,
            "passed": variance <= tolerance,
        },
    }
    _validate_document("report-package-manifest-v1.json", manifest)
    package_dir.mkdir(parents=True)
    for name, data in first.items():
        (package_dir / name).write_bytes(data)
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    manifest_path.write_bytes(manifest_bytes)
    ledger_entry: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "build",
        "package_id": package_id,
        "build_key": build_key,
        "feature_id": entry.feature_id,
        "feature_version": entry.version,
        "consent_id": consent["consent_id"],
        "manifest_sha256": _sha256(manifest_bytes),
        "artifacts": manifest["artifacts"],
        "run_twice_max_abs_diff": variance,
        "report_data_contract_version": REPORT_DATA_CONTRACT_VERSION,
    }
    if request.get("recorded_utc"):
        ledger_entry["recorded_utc"] = request["recorded_utc"]
    _append_ledger(ledger_path, ledger_entry)
    return {
        "status": "built",
        "package_id": package_id,
        "build_key": build_key,
        "manifest_sha256": _sha256(manifest_bytes),
        "run_twice_max_abs_diff": variance,
    }


def _expected_artifact_names(entry: FeatureEntry) -> set[str] | None:
    """Artifact filenames for a feature's data products, or None if unmapped."""
    names: set[str] = set()
    for product in entry.data_products:
        filename = _PRODUCT_FILES.get(product)
        if filename is None:
            return None
        names.add(filename)
    return names


def _build_key_for_manifest(manifest: Mapping[str, Any]) -> str:
    """Recompute build_key from manifest fields (mirrors _prepare_build)."""
    doc = {
        "feature_id": manifest.get("feature_id"),
        "feature_version": manifest.get("feature_version"),
        "renderer": manifest.get("renderer"),
        "inputs_sha256": manifest.get("inputs_sha256"),
        "options": manifest.get("options"),
        "report_data_contract_version": manifest.get("report_data_contract_version"),
        "schema_version": manifest.get("schema_version"),
    }
    return _sha256(_canonical(doc))


def _read_manifest_for_verify(
    target: Path, violations: list[str]
) -> tuple[dict[str, Any] | None, bytes | None, bool]:
    """Load manifest.json for verify; append violations, never raise."""
    manifest_path = target / "manifest.json"
    if not manifest_path.exists():
        violations.append("manifest.json: missing")
        return None, None, False
    manifest_bytes = manifest_path.read_bytes()
    try:
        parsed = json.loads(manifest_bytes.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        violations.append("manifest.json: invalid JSON")
        return None, manifest_bytes, False
    if not isinstance(parsed, dict):
        violations.append("manifest.json: expected an object")
        return None, manifest_bytes, False
    check_ok = True
    try:
        _check_json(parsed)
    except ReportLibrarySchemaError as exc:
        check_ok = False
        violations.extend(exc.violations)
    errors = _schema_errors("report-package-manifest-v1.json", parsed)
    if errors:
        violations.extend(errors)
    return parsed, manifest_bytes, check_ok and not errors


def _verify_manifest_contents(
    target: Path, manifest: dict[str, Any], violations: list[str]
) -> None:
    """Check registry identity, variance verdict, artifacts, and hashes."""
    artifacts = manifest["artifacts"]
    try:
        entry = get_feature(manifest["feature_id"])
    except UnknownFeatureError:
        violations.append(f"feature_id: {manifest['feature_id']!r} not in registry")
        entry = None
    if entry is not None:
        expected = _expected_artifact_names(entry)
        if expected is None or set(artifacts) != expected:
            violations.append(
                "artifacts: names must be exactly the feature data "
                f"products {sorted(expected) if expected else entry.data_products}"
            )
        variance = manifest["run_twice_variance"]
        tolerance = entry.validator.tolerance_absolute
        if type(tolerance) is bool or not _finite(tolerance) or tolerance < 0:
            violations.append(
                "run_twice_variance/tolerance_absolute: registry tolerance "
                "is not a finite number >= 0"
            )
        else:
            if variance.get("tolerance_absolute") != tolerance:
                violations.append(
                    "run_twice_variance/tolerance_absolute: does not match "
                    "the registry tolerance"
                )
            recomputed_passed = variance.get("max_abs_diff", math.inf) <= tolerance
            if variance.get("passed") is not recomputed_passed:
                violations.append(
                    "run_twice_variance/passed: inconsistent with "
                    "max_abs_diff and the registry tolerance"
                )
            if not recomputed_passed:
                violations.append(
                    "run_twice_variance: max_abs_diff exceeds the registry tolerance"
                )
    for name, digest in artifacts.items():
        artifact = target / name
        if not artifact.exists() or _sha256(artifact.read_bytes()) != digest:
            violations.append(f"artifacts/{name}: hash mismatch")
    recomputed_key = _build_key_for_manifest(manifest)
    if recomputed_key != manifest.get("build_key"):
        violations.append("build_key: does not match manifest fields")
    if manifest.get("package_id") != f"pkg_{recomputed_key[:16]}":
        violations.append("package_id: does not match recomputed build_key")
    if manifest.get("report_data_contract_version") != REPORT_DATA_CONTRACT_VERSION:
        violations.append(
            "report_data_contract_version: does not match the pinned contract"
        )


def _ledger_matches_manifest(
    manifest: dict[str, Any], manifest_bytes: bytes, entries: list[dict[str, Any]]
) -> bool:
    """True when some ledger entry binds exactly these manifest facts."""
    manifest_sha = _sha256(manifest_bytes)
    variance = manifest["run_twice_variance"]
    return any(
        e.get("build_key") == manifest.get("build_key")
        and e.get("manifest_sha256") == manifest_sha
        and e.get("artifacts") == manifest.get("artifacts")
        and e.get("consent_id") == manifest.get("consent_id")
        and e.get("package_id") == manifest.get("package_id")
        and e.get("feature_id") == manifest.get("feature_id")
        and e.get("feature_version") == manifest.get("feature_version")
        and e.get("run_twice_max_abs_diff") == variance.get("max_abs_diff")
        and e.get("report_data_contract_version")
        == manifest.get("report_data_contract_version")
        for e in entries
    )


def verify_package(
    base_dir: Path, package_dir: str, ledger_path: str
) -> dict[str, Any]:
    """Verify manifest schema, artifact hashes, and the ledger chain.

    A manifest that fails its schema is reported and never used further.
    Otherwise the manifest bytes must match a ledger entry on build_key,
    manifest_sha256, artifacts, consent_id, package/feature identity and
    run-twice diff; artifact names must be exactly the feature's data
    products; build_key/package_id are recomputed from manifest fields;
    and the recorded run-twice verdict is recomputed against the registry
    tolerance.
    """
    violations: list[str] = []
    target = _relative(base_dir, package_dir)
    manifest, manifest_bytes, schema_ok = _read_manifest_for_verify(target, violations)
    if schema_ok and manifest is not None:
        _verify_manifest_contents(target, manifest, violations)
    ledger_ok = True
    try:
        entries = _load_ledger(_relative(base_dir, ledger_path))
    except LedgerError as exc:
        entries, ledger_ok = [], False
        violations.append(str(exc))
    if schema_ok and manifest is not None and ledger_ok:
        assert manifest_bytes is not None
        if not _ledger_matches_manifest(manifest, manifest_bytes, entries):
            violations.append(
                "ledger: no entry matching build_key, manifest_sha256, "
                "artifacts, consent_id and run-twice diff for this manifest"
            )
    return {"valid": not violations, "violations": violations, "manifest": manifest}


def _status(
    base_dir: Path, package_dir: str, ledger_path: str | None
) -> dict[str, Any]:
    target = _relative(base_dir, package_dir)
    manifest_path = target / "manifest.json"
    result: dict[str, Any] = {
        "exists": manifest_path.exists(),
        "package_id": None,
        "build_key": None,
        "ledger_entries": 0,
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        result["package_id"] = manifest.get("package_id")
        result["build_key"] = manifest.get("build_key")
    if ledger_path:
        result["ledger_entries"] = len(_load_ledger(_relative(base_dir, ledger_path)))
    return result


def dispatch(request: Mapping[str, Any], *, base_dir: Path) -> dict[str, Any]:
    """Run one core operation; return the shared result envelope."""
    _validate_document("report-library-request-v1.json", dict(request))
    operation = request["operation"]
    if operation == "list_features":
        result: dict[str, Any] = {"features": [f.to_dict() for f in list_features()]}
    elif operation == "validate_options":
        result = {
            "options": validate_options(
                request["feature_id"], request.get("options") or {}
            )
        }
    elif operation == "build":
        result = build_package(request, base_dir=base_dir)
    elif operation == "verify":
        result = verify_package(
            base_dir, request["package_dir"], request["ledger_path"]
        )
    elif operation == "status":
        result = _status(base_dir, request["package_dir"], request.get("ledger_path"))
    elif operation == "read_ledger":
        result = {"entries": _load_ledger(_relative(base_dir, request["ledger_path"]))}
    else:  # pragma: no cover - schema enum guards this
        raise ReportLibrarySchemaError([f"operation: {operation!r}"])
    return {
        "schema_version": SCHEMA_VERSION,
        "operation": operation,
        "status": "ok",
        "result": result,
    }
