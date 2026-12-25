"""Fail-closed per-artifact and stream authorization policy (#17251 Slice A3).

Pure Design-by-Contract authorization checks for operations, artifact downloads,
and stream subscriptions under the opt-in tailnet access profile. Zero imports
from ``tailnet_boundary`` so Slices A1 and A3 stay cleanly composable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

ALLOWED_STREAM_CHANNELS = frozenset({"job_progress", "telemetry", "artifact_preview"})
OPERATION_ARTIFACT_READ = "artifact:read"
OPERATION_STREAM_SUBSCRIBE = "stream:subscribe"


class AuthorizationError(PermissionError):
    """Base authorization denial (maps to HTTP 403 / WS 1008)."""


class ArtifactAccessDeniedError(AuthorizationError):
    """Raised when an artifact download is denied or escapes ``artifact_root``."""


class StreamAccessDeniedError(AuthorizationError):
    """Raised when a stream subscription is denied or its session is revoked."""


def _require_non_blank(
    value: object, field_name: str, error_cls: type[AuthorizationError]
) -> str:
    """Require a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise error_cls(f"{field_name} must be a non-blank string.")
    return value


def _validate_relative_artifact_path(relative_path: object) -> str:
    """Validate that an artifact relative path cannot escape ``artifact_root``."""
    raw = _require_non_blank(
        relative_path, "ArtifactDescriptor.relative_path", ArtifactAccessDeniedError
    )
    if "\x00" in raw or "\\" in raw:
        raise ArtifactAccessDeniedError(
            "Artifact relative_path must not contain NUL bytes or backslashes."
        )
    posix = PurePosixPath(raw)
    if posix.is_absolute() or ".." in posix.parts:
        raise ArtifactAccessDeniedError(
            f"Artifact relative_path escapes artifact root: {raw!r}."
        )
    return raw


def _is_owner_or_granted(actor: ActorGrant, owner_login: str, job_id: str) -> bool:
    """Return True when *actor* owns *owner_login* or holds an explicit *job_id* grant."""
    return (
        actor.login.strip().lower() == owner_login.strip().lower()
        or job_id in actor.allowed_job_ids
    )


@dataclass(frozen=True)
class ActorGrant:
    """Explicit non-wildcard authorization grant for a verified tailnet actor."""

    login: str
    allowed_operations: frozenset[str]
    allowed_job_ids: frozenset[str] = frozenset()
    is_owner: bool = False

    def __post_init__(self) -> None:
        _require_non_blank(self.login, "ActorGrant.login", AuthorizationError)
        if not isinstance(self.is_owner, bool):
            raise TypeError(
                f"ActorGrant.is_owner must be a bool, got {type(self.is_owner).__name__}."
            )
        for op in self.allowed_operations:
            _require_non_blank(op, "allowed_operations entry", AuthorizationError)
            if "*" in op:
                raise AuthorizationError(
                    f"Wildcard operation grants are forbidden: {op!r}."
                )
        for job_id in self.allowed_job_ids:
            _require_non_blank(job_id, "allowed_job_ids entry", AuthorizationError)
            if "*" in job_id:
                raise AuthorizationError(
                    f"Wildcard job_id grants are forbidden: {job_id!r}."
                )


@dataclass(frozen=True)
class ArtifactDescriptor:
    """Metadata describing a job-scoped downloadable artifact."""

    artifact_id: str
    job_id: str
    owner_login: str
    relative_path: str

    def __post_init__(self) -> None:
        _require_non_blank(
            self.artifact_id,
            "ArtifactDescriptor.artifact_id",
            ArtifactAccessDeniedError,
        )
        _require_non_blank(
            self.job_id, "ArtifactDescriptor.job_id", ArtifactAccessDeniedError
        )
        _require_non_blank(
            self.owner_login,
            "ArtifactDescriptor.owner_login",
            ArtifactAccessDeniedError,
        )
        _validate_relative_artifact_path(self.relative_path)


@dataclass(frozen=True)
class StreamDescriptor:
    """Metadata describing a job-scoped live stream subscription."""

    stream_id: str
    job_id: str
    owner_login: str
    channel: str

    def __post_init__(self) -> None:
        _require_non_blank(
            self.stream_id, "StreamDescriptor.stream_id", StreamAccessDeniedError
        )
        _require_non_blank(
            self.job_id, "StreamDescriptor.job_id", StreamAccessDeniedError
        )
        _require_non_blank(
            self.owner_login, "StreamDescriptor.owner_login", StreamAccessDeniedError
        )
        if self.channel not in ALLOWED_STREAM_CHANNELS:
            raise StreamAccessDeniedError(
                f"Unsupported stream channel {self.channel!r}; "
                f"expected one of {sorted(ALLOWED_STREAM_CHANNELS)}."
            )


def resolve_artifact_path(artifact_root: Path, descriptor: ArtifactDescriptor) -> Path:
    """Resolve *descriptor.relative_path* strictly inside *artifact_root* (no symlink escape)."""
    root = Path(artifact_root).resolve()
    candidate = (root / descriptor.relative_path).resolve()
    if not candidate.is_relative_to(root):
        raise ArtifactAccessDeniedError(
            f"Resolved artifact path {candidate} escapes artifact root {root}."
        )
    return candidate


def authorize_operation(actor: ActorGrant, operation: str) -> None:
    """Fail closed unless *operation* is explicitly listed in *actor.allowed_operations*."""
    op = _require_non_blank(operation, "operation", AuthorizationError)
    if op not in actor.allowed_operations:
        raise AuthorizationError(
            f"Actor {actor.login!r} is not granted operation {op!r}."
        )


def authorize_artifact_download(
    actor: ActorGrant,
    descriptor: ArtifactDescriptor,
    *,
    artifact_root: Path,
) -> Path:
    """Authorize *actor* to download *descriptor* and return its confined filesystem path."""
    if OPERATION_ARTIFACT_READ not in actor.allowed_operations:
        raise ArtifactAccessDeniedError(
            f"Actor {actor.login!r} lacks {OPERATION_ARTIFACT_READ!r} permission."
        )
    if not _is_owner_or_granted(actor, descriptor.owner_login, descriptor.job_id):
        raise ArtifactAccessDeniedError(
            f"Actor {actor.login!r} is not authorized for artifact {descriptor.artifact_id!r}."
        )
    return resolve_artifact_path(artifact_root, descriptor)


def authorize_stream_subscription(
    actor: ActorGrant,
    descriptor: StreamDescriptor,
    *,
    session_revoked: bool = False,
) -> None:
    """Fail closed unless *actor* holds an active grant for *descriptor*."""
    if not isinstance(session_revoked, bool):
        raise TypeError(
            f"session_revoked must be a bool, got {type(session_revoked).__name__}."
        )
    if session_revoked:
        raise StreamAccessDeniedError(
            f"Session is revoked; denying stream {descriptor.stream_id!r}."
        )
    if OPERATION_STREAM_SUBSCRIBE not in actor.allowed_operations:
        raise StreamAccessDeniedError(
            f"Actor {actor.login!r} lacks {OPERATION_STREAM_SUBSCRIBE!r} permission."
        )
    if not _is_owner_or_granted(actor, descriptor.owner_login, descriptor.job_id):
        raise StreamAccessDeniedError(
            f"Actor {actor.login!r} is not authorized for stream {descriptor.stream_id!r}."
        )
