"""Cross-engine parity integrity hash chain and tamper checks (UD#14756, slice 2)."""

from __future__ import annotations

import copy
import json
import pickle

import numpy as np
import pytest

from src.shared.python.parity import integrity_chain as ic

pytestmark = pytest.mark.unit

MODEL = "a" * 64
CAPTURE = "b" * 64
Q_A = [0.1, -0.2, 0.3]
Q_B = [0.1, -0.2, 0.3000001]


def _id(**over: object) -> str:
    args: dict[str, object] = {
        "model_hash": MODEL,
        "capture_hash": CAPTURE,
        "operation": "fk",
        "state_a": Q_A,
        "state_b": Q_B,
        **over,
    }
    return ic.candidate_id(**args)  # type: ignore[arg-type]


def _bundle(label: str, prev: str | None, arrays: dict | None = None) -> dict:
    return ic.seal_bundle(
        {"label": label, "operation": "fk"},
        arrays if arrays is not None else {"q": Q_A},
        prev_digest=prev,
    )


def _chain(n: int = 3) -> list[dict]:
    out: list[dict] = []
    prev = None
    for i in range(n):
        out.append(_bundle(f"b{i}", prev))
        prev = out[-1]["digest"]
    return out


def test_candidate_id_is_deterministic_and_binds_every_input() -> None:
    base = _id()
    assert base == _id()
    assert len(base) == 64
    assert (
        len(
            {
                base,
                _id(model_hash="c" * 64),
                _id(capture_hash="c" * 64),
                _id(operation="replay"),
                _id(state_a=[0.1, -0.2, 0.4]),
                _id(state_b=[0.1, -0.2, 0.3]),
            }
        )
        == 6
    )


def test_one_bit_change_in_a_state_vector_changes_the_candidate_id() -> None:
    flipped = np.array(Q_A, dtype="<f8")
    flipped.view("<u8")[0] ^= 1
    assert _id(state_a=flipped) != _id()


def test_one_bit_change_fails_bundle_verification() -> None:
    bundle = _bundle("x", None)
    ic.verify_bundle(bundle, {"q": Q_A})
    flipped = np.array(Q_A, dtype="<f8")
    flipped.view("<u8")[1] ^= 1
    with pytest.raises(ic.IntegrityError, match="array digest"):
        ic.verify_bundle(bundle, {"q": flipped})


@pytest.mark.parametrize(
    "bad",
    [
        [True, 0.1],
        [0.1, float("nan")],
        [float("inf"), 0.1],
        [0.1, -float("inf")],
        np.array([True, False]),
        np.array([0.1, np.nan]),
        np.array([np.inf]),
        np.array([1, 2], dtype=object),
        [np.bool_(True)],
        ["0.1"],
        [],
        0.5,
        [[0.1, 0.2]],
    ],
)
def test_invalid_state_vectors_are_rejected_before_conversion(bad: object) -> None:
    with pytest.raises(ic.IntegrityError):
        _id(state_a=bad)


def test_malformed_hashes_and_operation_are_rejected() -> None:
    for kw in (
        {"model_hash": ""},
        {"capture_hash": "xyz"},
        {"model_hash": "A" * 64},
        {"operation": ""},
        {"operation": "bad op!"},
        {"operation": 7},
    ):
        with pytest.raises(ic.IntegrityError):
            _id(**kw)


def test_pickle_payload_fails_closed() -> None:
    bundle = _bundle("x", None)
    with pytest.raises(ic.IntegrityError, match="JSON"):
        ic.load_bundle(pickle.dumps(bundle))
    with pytest.raises(ic.IntegrityError, match="JSON"):
        ic.load_bundle(pickle.dumps(np.array([object()], dtype=object)))
    assert ic.load_bundle(json.dumps(bundle).encode()) == bundle
    with pytest.raises(ic.IntegrityError):
        ic.load_bundle(b'{"digest": NaN}')


def test_empty_digest_is_rejected_everywhere() -> None:
    with pytest.raises(ic.IntegrityError, match="digest"):
        _bundle("x", "")
    bundle = _bundle("x", None)
    for field in ("digest", "prev"):
        broken = copy.deepcopy(bundle)
        broken[field] = ""
        with pytest.raises(ic.IntegrityError):
            ic.verify_bundle(broken)
    with pytest.raises(ic.IntegrityError, match="array"):
        ic.seal_bundle({"a": 1}, {"q": []}, prev_digest=None)


def test_valid_chain_verifies_and_returns_the_head_digest() -> None:
    chain = _chain(3)
    assert ic.verify_chain(chain) == chain[-1]["digest"]


def test_tampered_payload_breaks_the_chain() -> None:
    chain = _chain(3)
    chain[1]["payload"]["label"] = "evil"
    with pytest.raises(ic.IntegrityError, match="digest"):
        ic.verify_chain(chain)


def test_broken_link_reorder_truncation_and_empty_chain_fail_closed() -> None:
    chain = _chain(3)
    relinked = copy.deepcopy(chain)
    relinked[2] = _bundle("b2", "d" * 64)
    with pytest.raises(ic.IntegrityError, match="link"):
        ic.verify_chain(relinked)
    with pytest.raises(ic.IntegrityError, match="link"):
        ic.verify_chain([chain[0], chain[2], chain[1]])
    with pytest.raises(ic.IntegrityError, match="genesis"):
        ic.verify_chain(chain[1:])
    with pytest.raises(ic.IntegrityError, match="empty"):
        ic.verify_chain([])


def test_envelope_rejects_non_finite_payload_numbers() -> None:
    with pytest.raises(ic.IntegrityError):
        ic.seal_bundle({"x": float("nan")}, {"q": Q_A}, prev_digest=None)
