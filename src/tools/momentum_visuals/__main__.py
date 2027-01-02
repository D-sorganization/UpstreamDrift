"""``python -m src.tools.momentum_visuals``: one flag per contract control."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence

from .controls import MomentumControls, run
from .tool_contract import momentum_visuals_contract

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the parser from the contract, so the flags cannot drift from it."""
    parser = argparse.ArgumentParser(description="Render Momentum Visuals.")
    contract = momentum_visuals_contract()
    properties = contract.input_schema["properties"]
    hints = contract.ui_hints.fields
    assert isinstance(properties, dict)
    for name, spec in properties.items():
        options: dict[str, object] = {"help": hints[name].help}
        if spec.get("type") == "array":
            options |= {"nargs": "+", "choices": spec["items"]["enum"]}
        elif "enum" in spec:
            options["choices"] = spec["enum"]
        elif spec.get("type") == "number":
            options["type"] = float
        parser.add_argument(
            "--" + name.replace("_", "-"),
            default=argparse.SUPPRESS,
            **options,  # type: ignore[arg-type]
        )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Validate the flags and render."""
    parser = build_parser()
    values = vars(parser.parse_args(argv))
    try:
        request = MomentumControls(**values)
    except ValueError as exc:
        parser.error(str(exc))
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = run(request)
    logger.info(
        "wrote %s files to %s", len(result["files"]), result["output_directory"]
    )


if __name__ == "__main__":
    main()
