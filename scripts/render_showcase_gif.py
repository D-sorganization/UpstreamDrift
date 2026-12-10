"""Showcase GIF entry point (#16466): guards first, then QC strip + ffmpeg commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from src.shared.python.qc.keyframes import KeyframeName
from src.shared.python.showcase.keyframe_strip import build_keyframe_strip
from src.shared.python.showcase.manifest import build_manifest, verify_manifest
from src.shared.python.showcase.mjcf_guard import verify_shaft
from src.shared.python.showcase.spec import HERO_SPEC, ffmpeg_palette_commands
from src.shared.python.showcase.spec import lower_third_rows, validate_run_states


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the showcase GIF pipeline."""
    p = argparse.ArgumentParser(prog="python -m scripts.render_showcase_gif")
    p.add_argument("--mjcf", type=Path, required=True)
    p.add_argument("--asset", action="append", default=[])
    p.add_argument("--keyframes-dir", type=Path, required=True)
    p.add_argument("--states", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    return p


def run_pipeline(args: argparse.Namespace) -> Path:
    """Run guards, emit the QC strip and manifest, and return the output dir."""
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
    stamps = tuple(states["timestamps_s"])
    validate_run_states(stamps, interpolated=bool(states["interpolated"]))
    mets = {str(k): float(v) for k, v in states["metrics"].items()}
    lower = lower_third_rows(mets, provenance=str(states["provenance"]))
    frames = {n: args.keyframes_dir / f"{n.value}.png" for n in KeyframeName}
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    build_keyframe_strip(frames, out_dir / "qc_strip.png")
    pat = str(out_dir / "frames" / "%04d.png")
    commands = ffmpeg_palette_commands(pat, str(out_dir / "hero.gif"), HERO_SPEC.fps)
    record: dict[str, Any] = {"manifest": manifest, "lower_third": lower._asdict()}
    record["ffmpeg"] = list(commands)
    (out_dir / "showcase_manifest.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return out_dir


def main(argv: list[str] | None = None) -> int:
    """Entry point: run the pipeline and report showcase errors on stderr."""
    args = build_parser().parse_args(argv)
    try:
        out_dir = run_pipeline(args)
    except (ValueError, RuntimeError) as exc:  # showcase errors are RuntimeErrors
        sys.stderr.write(f"error: {exc}\n")
        return 1
    print(f"showcase pipeline ok: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
