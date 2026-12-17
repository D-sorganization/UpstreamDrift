"""Cross-engine parity integrity hash chain and tamper checks (UD#14756, slice 2)."""

from __future__ import annotations

import copy
import json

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
    # Raw non-JSON bytes shaped like pickle streams; nothing here deserializes them.
    binary_pickle_stream = (
        b"\x80\x04\x95\x08\x00\x00\x00\x00\x00\x00\x00}\x94."  # not UTF-8
    )
    text_pickle_stream = b"cbuiltins\nobject\n."  # valid UTF-8, not JSON
    with pytest.raises(ic.IntegrityError, match="JSON"):
        ic.load_bundle(binary_pickle_stream)
    with pytest.raises(ic.IntegrityError, match="JSON"):
        ic.load_bundle(text_pickle_stream)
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


def _reseal(body: dict) -> dict:
    """Re-digest a tampered body so only the structure check can catch it."""
    import hashlib

    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**body, "digest": hashlib.sha256(text.encode("ascii")).hexdigest()}


def _without_digest(bundle: dict) -> dict:
    return {k: v for k, v in bundle.items() if k != "digest"}


# --- Defect 1 (review 6369643593): unauthenticated keys and structure ---------


def test_unauthenticated_top_level_key_is_rejected() -> None:
    bundle = _bundle("x", None)
    forged = {**bundle, "verdict": "ACCEPTED"}
    with pytest.raises(ic.IntegrityError, match="keys"):
        ic.verify_bundle(forged)
    chain = _chain(2)
    chain[1] = {**chain[1], "verdict": "ACCEPTED"}
    with pytest.raises(ic.IntegrityError, match="keys"):
        ic.verify_chain(chain)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("payload", [1, 2]),
        ("payload", "text"),
        ("payload", None),
        ("arrays", ["q"]),
        ("arrays", None),
        ("arrays", {"q": "not-a-digest"}),
        ("arrays", {"q": "A" * 64}),
        ("arrays", {"q": 7}),
    ],
)
def test_resealed_malformed_payload_or_arrays_is_rejected(
    field: str, value: object
) -> None:
    body = _without_digest(_bundle("x", None))
    body[field] = value
    forged = _reseal(body)
    with pytest.raises(ic.IntegrityError, match=field):
        ic.verify_bundle(forged)
    with pytest.raises(ic.IntegrityError, match=field):
        ic.verify_chain([forged])


@pytest.mark.parametrize("bad", [None, [], "bundle", 7])
def test_non_mapping_bundle_is_rejected(bad: object) -> None:
    with pytest.raises(ic.IntegrityError, match="mapping"):
        ic.verify_bundle(bad)  # type: ignore[arg-type]
    with pytest.raises(ic.IntegrityError, match="mapping"):
        ic.verify_chain([bad])  # type: ignore[list-item]


# --- Defect 2: complex truncation and OverflowError leak ----------------------


@pytest.mark.parametrize(
    "bad",
    [
        [np.complex128(1.0 + 2.0j)],
        [0.1, np.complex64(1.0)],
        [np.complex128(1.0 + 0.0j)],
        np.array([1.0 + 2.0j]),
        [1.0 + 2.0j],
    ],
)
def test_complex_values_are_rejected_not_truncated(bad: object) -> None:
    with pytest.raises(ic.IntegrityError, match="state_a"):
        _id(state_a=bad)


@pytest.mark.parametrize(
    "bad",
    [[10**400], [0.1, -(10**400)], [np.longdouble("1e4000")]],
)
def test_overflowing_values_raise_integrity_error(bad: object) -> None:
    wide = np.finfo(np.longdouble).max > np.finfo(np.float64).max
    if isinstance(bad[-1], np.longdouble) and not wide:  # type: ignore[index]
        pytest.skip("longdouble is float64 on this platform")
    with pytest.raises(ic.IntegrityError, match="state_a"):
        _id(state_a=bad)


# --- Defect 3: missing prev and duplicate JSON keys ---------------------------


def test_verify_chain_rejects_a_missing_prev() -> None:
    chain = _chain(2)
    for index in (0, 1):
        broken = copy.deepcopy(chain)
        del broken[index]["prev"]
        with pytest.raises(ic.IntegrityError, match="prev"):
            ic.verify_chain(broken)


def test_load_bundle_rejects_a_missing_prev() -> None:
    bundle = _bundle("x", None)
    del bundle["prev"]
    with pytest.raises(ic.IntegrityError, match="prev"):
        ic.load_bundle(json.dumps(bundle).encode())


@pytest.mark.parametrize(
    "suffix",
    [
        ', "prev": "' + "0" * 64 + '"}',
        ', "digest": "' + "e" * 64 + '"}',
    ],
)
def test_load_bundle_rejects_duplicate_top_level_keys(suffix: str) -> None:
    text = json.dumps(_bundle("x", None))
    with pytest.raises(ic.IntegrityError, match="duplicate"):
        ic.load_bundle((text[:-1] + suffix).encode())


def test_load_bundle_rejects_duplicate_nested_keys() -> None:
    text = json.dumps(_bundle("x", None)).replace(
        '"label": "x"', '"label": "x", "label": "evil"'
    )
    with pytest.raises(ic.IntegrityError, match="duplicate"):
        ic.load_bundle(text.encode())


def test_verify_chain_accepts_a_loaded_chain() -> None:
    chain = [ic.load_bundle(json.dumps(b).encode()) for b in _chain(3)]
    assert ic.verify_chain(chain) == chain[-1]["digest"]
