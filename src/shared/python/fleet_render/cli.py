"""Strict fleet-render command and JSON receipt."""

import json
import logging

import re
import sys
from collections.abc import Mapping, Sequence
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from .adapters import (
    DEFAULT_ADAPTERS,
    IDENTIFIER,
    CyclicConfigError,
    EnvDriftError,
    FleetRenderError,
    InputSchemaError,
    QcGateError,
    RenderBackendAdapter,
    RenderCrashError,
    RenderRequest,
    ValidatedRenderConfig,
    resolve_backend_adapter,
)

EXIT_PASS = 0
EXIT_INPUT_SCHEMA = InputSchemaError.exit_code
EXIT_ENV_DRIFT = EnvDriftError.exit_code
EXIT_RENDER_CRASH = RenderCrashError.exit_code
EXIT_QC_FAILURE = QcGateError.exit_code
MAX_CONFIG_DEPTH = 16
ENUMS = {
    "backend": tuple(DEFAULT_ADAPTERS),
    "tracer": ("off", "ball_arc", "club_path", "dual"),
    "collar": ("none", "polo", "mock_neck", "crew"),
    "camera": ("dtl", "face_on", "overhead", "follow_behind"),
    "shaft_flex": ("L", "A", "R", "S", "X", "TX"),
}


def parse_target_spec(target: str) -> tuple[str, str]:
    """Parse and validate a pinned ``<preset>@<commit>`` target specifier."""
    match = re.fullmatch(rf"({IDENTIFIER})@([0-9a-f]{{7,40}})", target)
    if not match:
        raise InputSchemaError("Expected preset@commit")
    return match[1], match[2]


def _bounded(value: object, low: float, high: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not low <= value <= high
    ):
        raise InputSchemaError("Invalid numeric value")
    return float(value)


def validate_render_config(config: Mapping[str, Any]) -> ValidatedRenderConfig:
    """Validate render config structure, enums, bounds, and nesting depth."""
    stack: list[tuple[Any, frozenset[int]]] = [(config, frozenset())]
    while stack:
        node, parents = stack.pop()
        if id(node) in parents or len(parents) > MAX_CONFIG_DEPTH:
            raise CyclicConfigError("Cycle or excessive nesting")
        if isinstance(node, (Mapping, list, tuple)):
            children = node.values() if isinstance(node, Mapping) else node
            stack.extend((v, parents | {id(node)}) for v in children)
    if not isinstance(config, Mapping) or set(config) != ENUMS.keys() | {
        "ball_pos_m",
        "shaft_flex_cpm",
    }:
        raise InputSchemaError("Invalid fields")
    for key, choices in ENUMS.items():
        if type(config[key]) is not str or config[key] not in choices:
            raise InputSchemaError(key)
    pos = config["ball_pos_m"]
    if not isinstance(pos, (list, tuple)) or len(pos) != 3:
        raise InputSchemaError("ball_pos_m")
    x, y, z = (_bounded(v, -500, 500) for v in pos)
    return ValidatedRenderConfig(
        config["backend"],
        config["tracer"],
        config["collar"],
        config["camera"],
        (x, y, z),
        config["shaft_flex"],
        _bounded(config["shaft_flex_cpm"], 180, 320),
    )


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise InputSchemaError("Duplicate keys")
    return fields


def _request(args: Sequence[str]) -> RenderRequest:
    if (
        len(args) not in (4, 6)
        or args[0] != "run"
        or any(re.search(r"[;|&$`\n\r\x00]", token) for token in args)
    ):
        raise InputSchemaError("Invalid command")
    preset, commit = parse_target_spec(args[1])
    options = dict(zip(args[2::2], args[3::2], strict=True))
    if (
        len(options) * 2 != len(args) - 2
        or "--config" not in options
        or options.keys() - {"--config", "--backend"}
    ):
        raise InputSchemaError("Invalid options")
    try:
        raw = json.loads(
            Path(options["--config"]).read_text(encoding="utf-8"),
            object_pairs_hook=_unique,
        )
    except (OSError, ValueError, RecursionError) as exc:
        raise InputSchemaError("Unreadable config") from exc
    config = validate_render_config(raw)
    if options.get("--backend", config.backend) != config.backend:
        raise InputSchemaError("Backend override")
    return RenderRequest(preset, commit, config.backend, config)


def _dispatch(
    request: RenderRequest, registry: Mapping[str, RenderBackendAdapter]
) -> list[str]:
    adapter = resolve_backend_adapter(request.backend, registry)
    try:
        adapter.check_environment()
    except EnvDriftError:
        raise
    except (Exception, SystemExit) as exc:
        raise EnvDriftError("Probe failed") from exc
    result = adapter.render(request)
    if result.backend != request.backend or not isinstance(result.artifacts, tuple):
        raise RenderCrashError("Invalid result")
    if not result.artifacts:
        raise RenderCrashError("No artifacts")
    for path in result.artifacts:
        if re.search(r"[\\:\x00-\x1f]", path) or {"", ".", ".."}.intersection(
            path.split("/")
        ):
            raise RenderCrashError("Invalid artifact path")
    return sorted(result.artifacts)


def main(
    argv: Sequence[str] | None = None,
    *,
    adapter_registry: Mapping[str, RenderBackendAdapter] | None = None,
) -> int:
    """Run the fleet-render CLI, emit one canonical JSON receipt, and return exit code."""
    payload: dict[str, Any] = {
        "schema_version": "fleet-render/1",
        "preset": None,
        "commit": None,
        "backend": None,
        "status": "fail",
        "artifacts": [],
        "error_kind": None,
        "next_action": None,
        "exit_code": EXIT_PASS,
    }
    try:
        args = sys.argv[1:] if argv is None else argv
        if args and args[0] == "flex":
            from .flex_overlay import render_overlay

            if len(args) != 6 or args[2] != "--config" or args[4] != "--output":
                raise InputSchemaError(
                    "Expected flex preset@commit --config FILE --output DIR"
                )
            preset, commit = parse_target_spec(args[1])
            payload.update(preset=preset, commit=commit, backend="flex")
            try:
                raw = json.loads(
                    Path(args[3]).read_text(encoding="utf-8"), object_pairs_hook=_unique
                )
            except (OSError, ValueError, RecursionError) as exc:
                raise InputSchemaError("Unreadable flex records") from exc
            payload.update(artifacts=render_overlay(raw, Path(args[5])), status="pass")
        else:
            request = _request(args)
            payload.update(
                preset=request.preset, commit=request.commit, backend=request.backend
            )
            registry = (
                DEFAULT_ADAPTERS if adapter_registry is None else adapter_registry
            )
            with redirect_stdout(sys.stderr):
                payload.update(artifacts=_dispatch(request, registry), status="pass")
    except Exception as exc:
        error = (
            exc
            if isinstance(exc, FleetRenderError)
            else RenderCrashError("Backend failed")
        )
        logging.getLogger(__name__).error("%s", error.error_kind)
        payload.update(
            exit_code=error.exit_code,
            error_kind=error.error_kind,
            next_action=error.next_action,
        )
    sys.stdout.write(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    )
    return int(payload["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
