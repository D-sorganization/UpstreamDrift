"""Unit security tests for #17251 Slice A3 per-artifact & stream authorization."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.api.tailnet_authorization import (
    ALLOWED_STREAM_CHANNELS,
    ActorGrant,
    ArtifactAccessDeniedError,
    ArtifactDescriptor,
    AuthorizationError,
    StreamAccessDeniedError,
    StreamDescriptor,
    authorize_artifact_download,
    authorize_operation,
    authorize_stream_subscription,
    resolve_artifact_path,
)

pytestmark = pytest.mark.unit

_OWNER = "owner@example.com"
_OTHER = "peer@example.com"


def _actor(
    login: str = _OWNER,
    ops: frozenset[str] = frozenset({"artifact:read", "stream:subscribe"}),
    jobs: frozenset[str] = frozenset(),
    *,
    is_owner: bool = False,
) -> ActorGrant:
    return ActorGrant(
        login=login,
        allowed_operations=ops,
        allowed_job_ids=jobs,
        is_owner=is_owner,
    )


def _artifact(
    relative_path: str = "job-1/report.json",
    *,
    job_id: str = "job-1",
    owner_login: str = _OWNER,
) -> ArtifactDescriptor:
    return ArtifactDescriptor(
        artifact_id="art-1",
        job_id=job_id,
        owner_login=owner_login,
        relative_path=relative_path,
    )


def _stream(
    channel: str = "job_progress",
    *,
    job_id: str = "job-1",
    owner_login: str = _OWNER,
) -> StreamDescriptor:
    return StreamDescriptor(
        stream_id="str-1",
        job_id=job_id,
        owner_login=owner_login,
        channel=channel,
    )


def test_actor_grant_rejects_wildcards_and_non_bool_is_owner() -> None:
    with pytest.raises(AuthorizationError, match="Wildcard"):
        _actor(ops=frozenset({"*"}))
    with pytest.raises(AuthorizationError, match="Wildcard"):
        _actor(jobs=frozenset({"*"}))
    with pytest.raises(TypeError, match="is_owner"):
        ActorGrant(
            login=_OWNER,
            allowed_operations=frozenset({"artifact:read"}),
            is_owner="yes",  # type: ignore[arg-type]
        )


def test_authorize_operation_requires_explicit_allowlist_even_for_owner() -> None:
    owner = _actor(ops=frozenset({"artifact:read"}), is_owner=True)
    authorize_operation(owner, "artifact:read")
    with pytest.raises(AuthorizationError):
        authorize_operation(owner, "job:delete")
    with pytest.raises(AuthorizationError):
        authorize_operation(owner, "   ")


def test_authorize_artifact_download_allows_owner_and_granted_job(
    tmp_path: Path,
) -> None:
    target = tmp_path / "job-1" / "report.json"
    target.parent.mkdir(parents=True)
    target.write_text("{}", encoding="utf-8")

    resolved_owner = authorize_artifact_download(
        _actor(), _artifact(), artifact_root=tmp_path
    )
    assert resolved_owner == target.resolve()

    peer = _actor(login=_OTHER, jobs=frozenset({"job-1"}))
    resolved_peer = authorize_artifact_download(
        peer, _artifact(), artifact_root=tmp_path
    )
    assert resolved_peer == target.resolve()


def test_authorize_artifact_download_denies_cross_tenant_and_missing_op(
    tmp_path: Path,
) -> None:
    target = tmp_path / "job-1" / "report.json"
    target.parent.mkdir(parents=True)
    target.write_text("{}", encoding="utf-8")

    with pytest.raises(ArtifactAccessDeniedError):
        authorize_artifact_download(
            _actor(login=_OTHER), _artifact(), artifact_root=tmp_path
        )
    with pytest.raises(ArtifactAccessDeniedError):
        authorize_artifact_download(
            _actor(ops=frozenset({"stream:subscribe"})),
            _artifact(),
            artifact_root=tmp_path,
        )


@pytest.mark.parametrize(
    "bad_rel",
    [
        "../secret.txt",
        "/etc/passwd",
        "job-1/../../escape.txt",
        "a\\b.txt",
        "a\x00b",
        "",
    ],
)
def test_artifact_descriptor_rejects_path_traversal(bad_rel: str) -> None:
    with pytest.raises(ArtifactAccessDeniedError):
        _artifact(relative_path=bad_rel)


def test_resolve_artifact_path_blocks_escaping_symlink(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    link = root / "link.txt"
    link.symlink_to(outside)

    with pytest.raises(ArtifactAccessDeniedError):
        resolve_artifact_path(root, _artifact(relative_path="link.txt"))


def test_stream_subscription_allows_authorized_active_channels() -> None:
    for channel in ALLOWED_STREAM_CHANNELS:
        authorize_stream_subscription(_actor(), _stream(channel=channel))
    peer = _actor(login=_OTHER, jobs=frozenset({"job-1"}))
    authorize_stream_subscription(peer, _stream())


def test_stream_subscription_denies_revoked_unlisted_missing_op_and_bad_channel() -> (
    None
):
    with pytest.raises(StreamAccessDeniedError):
        _stream(channel="admin_shell")
    with pytest.raises(StreamAccessDeniedError):
        authorize_stream_subscription(_actor(), _stream(), session_revoked=True)
    with pytest.raises(TypeError, match="session_revoked"):
        authorize_stream_subscription(_actor(), _stream(), session_revoked=1)  # type: ignore[arg-type]
    with pytest.raises(StreamAccessDeniedError):
        authorize_stream_subscription(_actor(login=_OTHER), _stream())
    with pytest.raises(StreamAccessDeniedError):
        authorize_stream_subscription(
            _actor(ops=frozenset({"artifact:read"})), _stream()
        )
