"""One fit, one club and one golfer model per showcase package (#18409).

Each part of a package (features, golfer, kinetics) writes a receipt next to its
outputs; ``check_package`` fails on any mismatch or missing part.

Renderer frames carry their own receipt; the parts built from them copy it.

usage: manifest check DIR PART [PART ...]
       manifest receipt DIR PART FIT CLUB GOLFER_FILE [GOLFER_FILE ...]
       manifest copy FRAMES_DIR DIR PART
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

RECEIPT = "receipt.json"
KEYS = ("fit", "club", "golfer")


def content_hash(paths: Iterable[Path]) -> str:
    """SHA-256 over the file contents, independent of where they live."""
    files = [Path(p) for p in paths]
    if not files:
        raise ValueError("nothing to hash")
    digest = hashlib.sha256()
    for path in files:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def write_receipt(
    folder: Path, part: str, fit: Path, club: str, golfer: Sequence[Path]
) -> dict[str, str]:
    """Record what ``part`` was made from; ``golfer`` lists the renderer files."""
    values = {
        "part": part,
        "fit": content_hash([fit]),
        "club": club,
        "golfer": content_hash(golfer),
    }
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / RECEIPT).write_text(json.dumps(values, indent=1), encoding="utf-8")
    return values


def check_package(root: Path, parts: Sequence[str]) -> list[str]:
    """Return problems; passing requires verified identities for every part."""
    found, problems = {}, []
    for part in parts:
        path = Path(root) / part / RECEIPT
        if not path.is_file():
            problems.append(f"{part}: no receipt, part is missing or unverified")
            continue
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            problems.append(f"{part}: unreadable receipt: {error}")
            continue
        errors = _receipt_errors(receipt, part)
        if errors:
            problems.extend(f"{part}: {error}" for error in errors)
            continue
        found[part] = receipt
    for key in KEYS:
        values = {part: receipt[key] for part, receipt in found.items()}
        if len(set(values.values())) > 1:
            shown = ", ".join(f"{p}={v[:12]}" for p, v in values.items())
            problems.append(f"{key} mismatch: {shown}")
    return problems


def _receipt_errors(receipt: object, part: str) -> list[str]:
    """Require an object with nonempty string identities and the expected part."""
    if not isinstance(receipt, dict):
        return ["receipt must be a JSON object"]
    errors = [
        f"{key} must be a nonempty string"
        for key in ("part", *KEYS)
        if not isinstance(receipt.get(key), str) or not receipt[key].strip()
    ]
    if receipt.get("part") != part:
        errors.append(f"part identity must match {part!r}")
    return errors


def copy_receipt(source: Path, folder: Path, part: str) -> None:
    """``part`` was composed from the frames in ``source``: same fit, club, golfer."""
    values = json.loads((Path(source) / RECEIPT).read_text(encoding="utf-8"))
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / RECEIPT).write_text(
        json.dumps(values | {"part": part}, indent=1), encoding="utf-8"
    )


def main(argv: Sequence[str]) -> int:
    """Run the manifest CLI to write, copy, or check package receipts."""
    command, args = (argv[0], argv[1:]) if argv else ("", argv)
    if command == "receipt" and len(args) >= 5:
        folder, part, fit, club, *golfer = args
        write_receipt(Path(folder), part, Path(fit), club, [Path(g) for g in golfer])
        return 0
    if command == "copy" and len(args) == 3:
        copy_receipt(Path(args[0]), Path(args[1]), args[2])
        return 0
    if command != "check" or len(args) < 2:
        raise SystemExit(__doc__)
    problems = check_package(Path(args[0]), args[1:])
    for problem in problems:
        print(f"FAIL {args[0]}: {problem}")
    if not problems:
        print(f"PASS {args[0]}: {', '.join(args[1:])} match")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
