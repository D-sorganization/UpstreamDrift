"""``ud-sim predict preregistration``: inspect and sign the pre-registration.

Signing is the repository owner's act. The command writes a signed copy, and
touches the committed document only when told to with ``--in-place``.

:func:`check_output` and :func:`write_output` are how every ``predict`` command
writes a file: none but ``sign --in-place`` may write the committed document.

The package is imported inside the functions so that building the parser stays
cheap.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.sim_run.predict_inputs import MAX_DOCUMENT_BYTES, load_document

if TYPE_CHECKING:
    from src.shared.python.prediction_validation.preregistration import (
        PreRegistration,
    )

__all__ = [
    "add_preregistration_command",
    "check_output",
    "preregistration_command",
    "read_document",
    "write_output",
]


def add_preregistration_command(subparsers: argparse._SubParsersAction) -> None:
    """Register ``preregistration status`` and ``preregistration sign``."""
    group = subparsers.add_parser(
        "preregistration", help="Inspect or sign the pre-registration"
    )
    commands = group.add_subparsers(dest="preregistration_command", required=True)
    status = commands.add_parser(
        "status",
        help="Show state, digest and sign-off",
        description=(
            "Show state, digest and sign-off. Exit codes: 0 consistent; 1 the "
            "sign-off does not verify against the document; 2 unreadable."
        ),
    )
    sign = commands.add_parser(
        "sign",
        help="Write a signed copy (repository owner only)",
        description=(
            "Write a signed and pinned copy of the pre-registration. Signing is "
            "the repository owner's act; no automated agent may run it."
        ),
    )
    for parser in (status, sign):
        parser.add_argument(
            "--path",
            type=Path,
            default=None,
            help="document to read (default: the committed one)",
        )
    sign.add_argument("--signed-by", required=True, help="who accepts the rules")
    sign.add_argument("--signed-on", required=True, help="date as YYYY-MM-DD")
    sign.add_argument("--out", type=Path, required=True, help="signed copy to write")
    sign.add_argument(
        "--in-place",
        action="store_true",
        help="allow --out to be the committed document, which must be the source",
    )
    sign.add_argument(
        "--force", action="store_true", help="overwrite an existing --out file"
    )


def _committed_path() -> Path:
    from src.shared.python.prediction_validation import preregistration

    return preregistration.DEFAULT_PREREGISTRATION_PATH


def read_document(path: Path) -> Any:
    """Read one JSON input file within the document limits.

    Raises:
        ContractError: If the file is too large or deep, or is not JSON.
        OSError: If it cannot be read.
    """
    # One byte beyond the limit is enough to refuse, whatever the file is.
    with path.open("rb") as handle:
        data = handle.read(MAX_DOCUMENT_BYTES + 1)
    return load_document(data, str(path))


def _document(path: Path) -> dict[str, Any]:
    from src.shared.python.prediction_validation.errors import PreRegistrationError

    document = read_document(path)
    if not isinstance(document, dict):
        raise PreRegistrationError(f"{path} must hold a JSON object")
    return document


def _ceiling_lines(record: PreRegistration) -> list[str]:
    """Return every noise ceiling as the owner should read it before signing."""
    from src.shared.python.prediction_validation.noise_ceilings import ceiling_lines

    rules = record.paired_study
    return ceiling_lines(
        rules.max_noise_sd, record.plausible_ranges, rules.noise_ceiling_basis
    )


def _status(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.errors import PreRegistrationError
    from src.shared.python.prediction_validation.preregistration import (
        PreRegistration,
        SignOffStatus,
    )

    # Not ``load_preregistration``: a broken pin must still be described.
    record = PreRegistration.from_dict(_document(args.path or _committed_path()))
    block = record.sign_off
    lines = [
        f"protocol_id: {record.protocol_id}",
        f"state: {block.status.value}",
        f"body_digest: {record.body_digest()}",
    ]
    if block.status is SignOffStatus.SIGNED:
        lines += [f"signed_by: {block.signed_by}", f"signed_on: {block.signed_on}"]
    if record.open_noise_ceilings:
        names = ", ".join(record.open_noise_ceilings)
        lines.append(f"noise ceilings to decide before signing: {names}")
    lines += _ceiling_lines(record)
    code = 0
    try:
        record.verify_pin()
    except PreRegistrationError as exc:
        lines.append(f"pin: NOT verified: {exc}")
        code = 1
    else:
        lines.append("pin: verified" if record.is_signed else "pin: none (unsigned)")
    sys.stdout.write("\n".join(lines) + "\n")
    return code


def _is_same_file(first: Path, second: Path) -> bool:
    # ``realpath``, unlike ``resolve``, does not raise on a loop of links.
    if os.path.realpath(first) == os.path.realpath(second):
        return True
    # Hard links and case-insensitive file systems.
    return first.exists() and second.exists() and first.samefile(second)


def check_output(out: Path, *, force: bool, sign_in_place: bool = False) -> Path:
    """Return where ``out`` may be written, or refuse.

    Args:
        out: Requested output file.
        force: Whether an existing file may be overwritten.
        sign_in_place: True only for ``sign --in-place``, the one way to write
            the committed pre-registration.

    Raises:
        PreRegistrationError: If ``out`` is the committed pre-registration.
        ContractError: If ``out`` exists and may not be overwritten.
    """
    from src.shared.python.prediction_validation.errors import (
        ContractError,
        PreRegistrationError,
    )

    if _is_same_file(out, _committed_path()):
        if not sign_in_place:
            raise PreRegistrationError(
                f"{out} is the committed pre-registration; only "
                "`preregistration sign --in-place` may write it"
            )
        # Write through a link, so that the link stays a link.
        return Path(os.path.realpath(out))
    if os.path.exists(out) and not os.path.isfile(out):
        raise ContractError(f"{out} is not a regular file")
    if os.path.lexists(out) and not force:
        raise ContractError(f"{out} exists; pass --force to overwrite it")
    return out


def _mode_for(target: Path) -> int:
    """Return the permissions of ``target``, or those of a new file."""
    if target.exists():
        return stat.S_IMODE(target.stat().st_mode)
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


def write_output(
    text: str, out: Path, *, force: bool, sign_in_place: bool = False
) -> None:
    """Write ``text`` atomically: all of it, or nothing changes.

    Raises:
        PredictionValidationError: As for :func:`check_output`, or if the text
            is not Unicode.
        OSError: If the file cannot be written.
    """
    from src.shared.python.prediction_validation.errors import ContractError

    target = check_output(out, force=force, sign_in_place=sign_in_place)
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ContractError("the output holds text that is not Unicode") from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    temporary = Path(name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(_mode_for(target))
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _sign(args: argparse.Namespace) -> int:
    from src.shared.python.prediction_validation.errors import PreRegistrationError
    from src.shared.python.prediction_validation.preregistration import (
        PreRegistration,
        signed_document,
    )

    committed = _committed_path()
    source = args.path or committed
    if args.in_place and not _is_same_file(source, committed):
        raise PreRegistrationError(
            "--in-place signs the committed pre-registration; --path must be it"
        )
    check_output(args.out, force=args.force, sign_in_place=args.in_place)
    signed = signed_document(
        _document(source),
        signed_by=args.signed_by,
        signed_on=args.signed_on,
    )
    text = json.dumps(signed, indent=2, ensure_ascii=False) + "\n"
    write_output(text, args.out, force=args.force, sign_in_place=args.in_place)
    lines = [f"wrote {args.out}", *_ceiling_lines(PreRegistration.from_dict(signed))]
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


def preregistration_command(args: argparse.Namespace) -> int:
    """Run ``status`` or ``sign``; refusals propagate to ``predict_command``."""
    handler = _status if args.preregistration_command == "status" else _sign
    return handler(args)
