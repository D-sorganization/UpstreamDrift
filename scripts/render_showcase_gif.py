"""Showcase GIF entry point (#16466): guards first, then QC strip + ffmpeg commands."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import sys
from typing import Any

from src.shared.python.qc.keyframes import KeyframeName
from src.shared.python.showcase import (
    HERO_SPEC,
    HeldAssetError,
    KeyframeStripError,
    ManifestPinError,
    ShaftError,
    build_keyframe_strip,
    build_manifest,
    ffmpeg_palette_commands,
    lower_third_rows,
    validate_run_states,
    verify_manifest,
    verify_shaft,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m scripts.render_showcase_gif")
    p.add_argument("--mjcf", type=Path, required=True)
    p.add_argument(
        "--asset", action="append", default=[], help="SHA-pin relpath (repeatable)"
    )
    p.add_argument("--keyframes-dir", type=Path, required=True)
    p.add_argument("--states", type=Path, required=True, help="run output JSON")
    p.add_argument("--out-dir", type=Path, required=True)
    return p


def run_pipeline(args: argparse.Namespace) -> Path:
    mjcf = args.mjcf.resolve()
    root = mjcf.parent
    if not args.asset:
        raise ValueError("pass --asset relpaths to SHA-pin")
    manifest = build_manifest(root, tuple(args.asset))
    verify_manifest(root, manifest)
    try:
        states: dict[str, Any] = json.loads(args.states.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read run states {args.states}: {exc}") from exc
    verify_shaft(mjcf, tip_deflection_m=tuple(states.get("tip_deflection_m", ())))
    validate_run_states(
        tuple(states["timestamps_s"]), interpolated=bool(states["interpolated"])
    )
    lower = lower_third_rows(
        {str(k): float(v) for k, v in states["metrics"].items()},
        provenance=str(states["provenance"]),
    )
    frames = {n: args.keyframes_dir / f"{n.value}.png" for n in KeyframeName}
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    build_keyframe_strip(frames, out_dir / "qc_strip.png")
    commands = ffmpeg_palette_commands(
        str(out_dir / "frames" / "%04d.png"), str(out_dir / "hero.gif"), HERO_SPEC.fps
    )
    record = {
        "manifest": manifest,
        "lower_third": {
            "metric_row": lower.metric_row,
            "provenance_row": lower.provenance_row,
        },
        "qc_strip": "qc_strip.png",
        "ffmpeg": list(commands),
        "hero_spec": dataclasses.asdict(HERO_SPEC),
    }
    (out_dir / "showcase_manifest.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        out_dir = run_pipeline(args)
    except (
        ValueError,
        HeldAssetError,
        ManifestPinError,
        ShaftError,
        KeyframeStripError,
    ) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    print(f"showcase pipeline ok: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
