"""Removal ledger for architecture-budget waivers.

The waiver inventory is governed by one frozen baseline plus one removal
fragment per pull request. A waiver PR adds a new fragment file and edits no
shared constant, so concurrent waiver PRs do not collide.

Invariant enforced by the tests: live keys == baseline - union(removals).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

Key = tuple[str, str, str]

LEDGER_DIR = Path(__file__).resolve().parent / "architecture_budget_ledger"
BASELINE_PATH = LEDGER_DIR / "baseline.tsv"
REMOVALS_DIR = LEDGER_DIR / "removals"
_WAVE0 = "wave0"
_COHORTS = frozenset({_WAVE0, "-"})


def keys_digest(keys: Iterable[Key]) -> str:
    """Return the sha256 of the sorted key tuple (order-independent)."""
    return hashlib.sha256(repr(tuple(sorted(keys))).encode()).hexdigest()


def _key(parts: object, source: str) -> Key:
    if (
        not isinstance(parts, (list, tuple))
        or len(parts) != 3
        or not all(isinstance(p, str) and p and p == p.strip() for p in parts)
    ):
        raise ValueError(f"{source}: malformed waiver key {parts!r}")
    return (parts[0], parts[1], parts[2])


def load_baseline(path: Path = BASELINE_PATH) -> tuple[frozenset[Key], frozenset[Key]]:
    """Return ``(all_keys, wave0_keys)`` from the frozen baseline.

    Raises:
        ValueError: on a malformed row, an unknown cohort or a duplicate key.

    Postcondition: ``wave0_keys <= all_keys``.
    """
    keys: set[Key] = set()
    wave0: set[Key] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        source = f"{path.name}:{number}"
        fields = line.split("\t")
        if len(fields) != 4 or fields[3] not in _COHORTS:
            raise ValueError(f"{source}: expected path, symbol, rule, cohort")
        key = _key(fields[:3], source)
        if key in keys:
            raise ValueError(f"{source}: duplicate baseline key {key}")
        keys.add(key)
        if fields[3] == _WAVE0:
            wave0.add(key)
    return frozenset(keys), frozenset(wave0)


def load_removals(directory: Path = REMOVALS_DIR) -> dict[Key, str]:
    """Return ``{removed key: fragment file name}`` for every fragment.

    Raises:
        ValueError: on a malformed fragment, a file name that does not start
            with its issue number, or a key claimed by two fragments.
    """
    owners: dict[Key, str] = {}
    for fragment in sorted(directory.glob("*.json")):
        payload = json.loads(fragment.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{fragment.name}: fragment must be a JSON object")
        issue = payload.get("issue")
        if type(issue) is not int or issue <= 0:
            raise ValueError(f"{fragment.name}: 'issue' must be a positive integer")
        if fragment.stem.split("-", 1)[0] != str(issue):
            raise ValueError(f"{fragment.name}: file name must start with '{issue}-'")
        if not str(payload.get("reason", "")).strip():
            raise ValueError(f"{fragment.name}: 'reason' must be non-empty")
        removed = payload.get("removed")
        if not isinstance(removed, list) or not removed:
            raise ValueError(f"{fragment.name}: 'removed' must be a non-empty list")
        for parts in removed:
            key = _key(parts, fragment.name)
            if key in owners:
                raise ValueError(
                    f"{key} is removed by both {owners[key]} and {fragment.name}"
                )
            owners[key] = fragment.name
    return owners


def expected_live_keys(
    baseline: frozenset[Key], removals: Mapping[Key, str]
) -> frozenset[Key]:
    """Return the keys the config must hold: ``baseline - removals``.

    Raises:
        ValueError: when a fragment removes a key the baseline never held.
    """
    phantom = sorted(set(removals) - baseline)
    if phantom:
        raise ValueError(f"fragments remove keys absent from the baseline: {phantom}")
    return baseline - set(removals)


def fragment_template(keys: Iterable[Key]) -> str:
    """Return copy-ready fragment JSON for ``keys`` (used in failure messages)."""
    body = {"issue": 0, "reason": "<why>", "removed": [list(k) for k in sorted(keys)]}
    return json.dumps(body, indent=2)
