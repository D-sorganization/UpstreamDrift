"""Default access policy and audit sink for the launcher's Sidekick actions.

``SidekickActionService`` dispatches freely and audits nowhere unless it is
given a policy and a sink. The launcher gave it neither (#17305), so an
assistant could run any registered action with no confirmation and no record.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from src.shared.python.logging_pkg.logging_config import get_logger
from src.shared.python.sidekick.agent.access_policy import SidekickActionPolicy
from src.shared.python.sidekick.agent.action_audit import JsonlActionAudit
from src.shared.python.sidekick.agent.action_service import RecordedCall

__all__ = [
    "AUDIT_LOG_ENV",
    "default_action_policy",
    "default_audit_sink",
]

#: When set, every action call is appended to this JSONL file.
AUDIT_LOG_ENV = "UPSTREAMDRIFT_SIDEKICK_AUDIT_LOG"

logger = get_logger(__name__)


def default_action_policy() -> SidekickActionPolicy:
    """Reads and writes allowed; destructive actions need ``_confirmed=True``.

    The launcher's actions are ones the user can already do by hand, so writes
    stay allowed. Pass a stricter policy to the service factory to narrow them.
    """
    return SidekickActionPolicy.permissive()


def _log_call(call: RecordedCall) -> None:
    logger.info(
        "sidekick action %s ok=%s dry_run=%s",
        call.action_id,
        call.result.ok,
        call.dry_run,
    )


def default_audit_sink() -> Callable[[RecordedCall], None]:
    """Audit to the JSONL file named by the environment, else to the log."""
    configured = os.environ.get(AUDIT_LOG_ENV, "").strip()
    if not configured:
        return _log_call
    path = Path(configured).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    return JsonlActionAudit(path=path)
