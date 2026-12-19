"""Failing-first offline TDD & DbC suite (#16719). Refs #16719."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.model_appearance import face_match_staging_orchestrator as m

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
MOD_PATH = Path(m.__file__)
CFG_PATH = REPO_ROOT / "src/config/face_match_staging_orchestrator_16719.json"


_Fixture = tuple[
    m.StagingOrchestratorSettings,
    m.PhotoQcVerdict,
    m.CanonicalBasisFitInput,
    m.PhysicsInvarianceSnapshot,
    m.StagedTextureRef,
]


def _fixture(tmp_path: Path) -> _Fixture:
    a = np.array
    vb = a([[0, 0, 0], [0.1, 0.02, 0.12], [0.1, -0.02, 0.12], [0.11, 0, 0.09]])
    faces = a([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int64)
    uvs = a([[0.5, 0.05], [0.35, 0.65], [0.65, 0.65], [0.5, 0.45]])
    w = a([[0.5, 0.5], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    basis = np.zeros((12, 2))
    basis[3, 0], basis[6, 0], basis[9, 1] = 0.010, 0.010, 0.008
    td = a([[0, 0, 0], [0.005, 0, 0], [0.005, 0, 0], [0.004, 0, 0]])
    fit = m.CanonicalBasisFitInput(
        "z_up_rh",
        "SI_meters",
        vb,
        faces,
        uvs,
        w,
        a([0.0, 1.0, 1.0, 0.8]),
        basis,
        vb + td,
    )
    iner = a([[0.12, 0.10, 0.08], [0.35, 0.30, 0.22], [0.03, 0.03, 0.02]])
    z2 = a([0, 0], dtype=np.int64)
    phys = m.PhysicsInvarianceSnapshot(
        52, a([11.2, 24.8, 6.4]), iner, a([[-0.5, 0.5], [-0.4, 0.4]]), z2, z2
    )
    raw = b"clean-room-cc0-linear-albedo"
    (tmp_path / "albedo_lin.bin").write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    tex = m.StagedTextureRef(
        "albedo_lin.bin", sha, len(raw), "linear", "canonical_cc0", "CC0-1.0"
    )
    s = m.load_staging_orchestrator_settings(CFG_PATH)
    return s, m.PhotoQcVerdict(True, 0.52, 0.018, None), fit, phys, tex


def test_staged_fit_and_neutral_fallback(tmp_path: Path) -> None:
    """AC-02, AC-03, AC-04: Masked fit, neutral fallback, nq==52, and manifest."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    res = m.run_staged_face_match("golfer_alpha", tmp_path, qc, fit, phys, phys, tex, s)
    assert not res.used_fallback and res.publication_tier == "staging_only"
    assert np.allclose(res.v_fit_m[0], fit.v_base_m[0], atol=0.0)
    assert np.isclose(res.v_fit_m[1, 0], 0.105, atol=1e-4)
    man = json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))
    assert man["schema_version"] == "necromatcher-face-staging/1"
    assert man["appearance_only"] is True and man["nq"] == 52
    bad_qc = m.PhotoQcVerdict(False, 0.21, 0.09, "low_sface")
    fb = m.run_staged_face_match(
        "golfer_alpha", tmp_path, bad_qc, fit, phys, phys, tex, s
    )
    assert fb.used_fallback is True and fb.fallback_reason == "low_sface"
    assert np.array_equal(fb.v_fit_m, fit.v_base_m)
    assert np.array_equal(fb.morph_weights, np.zeros(2, dtype=np.float64))


def test_rejects_bool_nan_luminance_physics_and_repo(tmp_path: Path) -> None:
    """AC-01, AC-03, AC-04: Bool/NaN, luminance, nq!=52, or repo path fail."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    nan_v = fit.v_base_m.copy()
    nan_v[1, 0] = np.nan
    b_in = replace(fit, v_base_m=fit.v_base_m.astype(bool))
    n_in = replace(fit, v_base_m=nan_v)
    lum = replace(tex, normal_source="luminance_derived")
    c53 = replace(phys, nq=53)
    err = m.FaceStagingContractError
    for exc, pat, out, f_i, cand, t in (
        (TypeError, "bool", tmp_path, b_in, phys, tex),
        (err, "finite", tmp_path, n_in, phys, tex),
        (err, "normal_source", tmp_path, fit, phys, lum),
        (err, "nq|52", tmp_path, fit, c53, tex),
        (err, "staging", REPO_ROOT / "assets/staged", fit, phys, tex),
        (err, "staging", tmp_path / ".." / "staging_out", fit, phys, tex),
    ):
        with pytest.raises(exc, match=pat):
            m.run_staged_face_match("golfer_alpha", out, qc, f_i, phys, cand, t, s)


def test_ast_hygiene_zero_gpl_imports_and_standing_holds() -> None:
    """AC-05, AC-06: No bare assert/print/GPL imports; zero diff on holds."""
    tree = ast.parse(MOD_PATH.read_text(encoding="utf-8"))
    bad = {"bpy", "bmesh", "mathutils", "mpfb", "makehuman"}
    bad |= {"PyQt6", "mica", "deca", "bfm", "arcface"}
    for n in ast.walk(tree):
        assert not isinstance(n, ast.Assert)
        assert not (isinstance(n, ast.Call) and getattr(n.func, "id", "") == "print")
        if isinstance(n, ast.Import):
            assert all(a.name.split(".")[0] not in bad for a in n.names)
        if isinstance(n, ast.ImportFrom) and n.module:
            assert n.module.split(".")[0] not in bad
    pats = ("**/driver-head-460cc.*", "**/*capsuled-hand*", "**/*capsuled_hand*")
    holds = sorted(
        {
            p.relative_to(REPO_ROOT).as_posix()
            for pat in pats
            for p in REPO_ROOT.glob(pat)
            if p.is_file() and ".git" not in p.parts
        }
    )
    if holds:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--", *holds],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert out.strip() == ""


def _cfg(tmp_path: Path, **over: object) -> Path:
    raw = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    raw.update(over)
    out = tmp_path / "cfg.json"
    out.write_text(json.dumps(raw), encoding="utf-8")
    return out


@pytest.mark.parametrize(
    "over",
    [
        {"max_vertex_delta_m": -1.0},
        {"max_vertex_delta_m": 0.0},
        {"physics_parity_atol": float("inf")},
        {"max_morph_weight": float("inf")},
        {"ridge_lambda": -5.0},
        {"max_vertex_delta_m": "0.025"},
        {"skin_weight_sum_atol": True},
        {"expected_nq": 52.0},
        {"expected_nq": True},
        {"expected_nq": 0},
        {"allowed_spdx_licenses": []},
        {"allowed_normal_sources": ["none", ""]},
        {"forbidden_repo_subdirs": "src"},
        {"unexpected_key": 1},
    ],
)
def test_settings_loader_rejects_gate_disabling_values(
    tmp_path: Path, over: dict[str, object]
) -> None:
    """Every settings field is validated on load (review 6403576321 item 1)."""
    with pytest.raises(m.FaceStagingContractError):
        m.load_staging_orchestrator_settings(_cfg(tmp_path, **over))
    raw = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    del raw["ridge_lambda"]
    (tmp_path / "missing.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(m.FaceStagingContractError):
        m.load_staging_orchestrator_settings(tmp_path / "missing.json")


def test_photo_qc_verdict_must_be_strict_bool_with_finite_scores(
    tmp_path: Path,
) -> None:
    """Truthy non-bool passed or NaN scores fail closed (item 2)."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    for bad in (
        replace(qc, passed=cast(Any, "False")),
        replace(qc, passed=cast(Any, 1)),
        replace(qc, sface_cosine=float("nan")),
        replace(qc, landmark_rms_norm=float("inf")),
        replace(qc, reason=cast(Any, 3)),
    ):
        with pytest.raises(m.FaceStagingContractError, match="photo_qc"):
            m.run_staged_face_match(
                "golfer_alpha", tmp_path, bad, fit, phys, phys, tex, s
            )
    ok = m.run_staged_face_match(
        "golfer_alpha",
        tmp_path,
        replace(qc, passed=cast(Any, np.bool_(True))),
        fit,
        phys,
        phys,
        tex,
        s,
    )
    assert ok.used_fallback is False


def test_object_array_bool_faces_topology_and_raw_errors(tmp_path: Path) -> None:
    """Items 3-5: object-array bools, face topology, list snapshots, NUL path."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    obj_bool = np.array([[True, 0, 0]] * 4, dtype=object)
    with pytest.raises(TypeError, match="bool"):
        m.run_staged_face_match(
            "golfer_alpha",
            tmp_path,
            qc,
            replace(fit, v_base_m=obj_bool),
            phys,
            phys,
            tex,
            s,
        )
    for faces in ([[0, 1, 99]], [[0, 1, -1]], [[0, 1]]):
        bad_fit = replace(fit, faces=np.array(faces, dtype=np.int64))
        with pytest.raises(m.FaceStagingContractError, match="faces"):
            m.run_staged_face_match(
                "golfer_alpha", tmp_path, qc, bad_fit, phys, phys, tex, s
            )
    as_lists = replace(
        phys,
        body_mass_kg=cast(Any, phys.body_mass_kg.tolist()),
        body_inertia_kgm2=cast(Any, phys.body_inertia_kgm2.tolist()),
        jnt_range_rad=cast(Any, phys.jnt_range_rad.tolist()),
    )
    m.verify_appearance_only_parity(as_lists, phys, s)
    shifted = replace(as_lists, body_mass_kg=cast(Any, [11.2, 24.8, 6.5]))
    with pytest.raises(m.FaceStagingContractError, match="body_mass_kg"):
        m.verify_appearance_only_parity(shifted, phys, s)
    with pytest.raises(m.FaceStagingContractError, match="NUL"):
        m.write_staging_manifest(
            "golfer_alpha",
            tmp_path,
            replace(tex, rel_posix_path="a\x00b"),
            s,
            False,
            None,
        )


@pytest.mark.parametrize("entry", ["settings", "fit", "parity", "photo_qc"])
def test_oversize_int_is_a_contract_error_not_overflow(
    tmp_path: Path, entry: str
) -> None:
    """An int beyond float range raises FaceStagingContractError, never OverflowError."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    huge = 10**400
    with pytest.raises(m.FaceStagingContractError):
        if entry == "settings":
            m.load_staging_orchestrator_settings(
                _cfg(tmp_path, max_vertex_delta_m=huge)
            )
        elif entry == "fit":
            big = np.array([[huge, 0, 0]] * 4, dtype=object)
            bad_fit = replace(fit, v_base_m=big)
            m.run_staged_face_match(
                "golfer_alpha", tmp_path, qc, bad_fit, phys, phys, tex, s
            )
        elif entry == "parity":
            bad = replace(phys, body_mass_kg=cast(Any, [huge, 1, 1]))
            m.verify_appearance_only_parity(bad, phys, s)
        else:
            bad_qc = replace(qc, sface_cosine=cast(Any, huge))
            m.run_staged_face_match(
                "golfer_alpha", tmp_path, bad_qc, fit, phys, phys, tex, s
            )


_WrongArgCall = Any


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.run_staged_face_match(
                "golfer_alpha", tmp, qc, cast(Any, None), phys, phys, tex, s
            ),
            id="run-fit-none",
        ),
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.run_staged_face_match(
                "golfer_alpha", tmp, qc, fit, phys, phys, tex, cast(Any, None)
            ),
            id="run-settings-none",
        ),
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.run_staged_face_match(
                "golfer_alpha", tmp, qc, fit, phys, phys, cast(Any, None), s
            ),
            id="run-texture-none",
        ),
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.run_staged_face_match(
                cast(Any, ["x"]), tmp, qc, fit, phys, phys, tex, s
            ),
            id="run-slug-list",
        ),
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.run_staged_face_match(
                "golfer_alpha", cast(Any, str(tmp)), qc, fit, phys, phys, tex, s
            ),
            id="run-staging-str",
        ),
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.run_staged_face_match(
                "golfer_alpha",
                tmp,
                qc,
                replace(fit, v_base_m=cast(Any, [[0, 0, 0], [1, 2]])),
                phys,
                phys,
                tex,
                s,
            ),
            id="run-ragged-vertices",
        ),
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.run_staged_face_match(
                "golfer_alpha",
                tmp,
                qc,
                replace(fit, v_base_m=cast(Any, "abc")),
                phys,
                phys,
                tex,
                s,
            ),
            id="run-string-vertices",
        ),
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.run_staged_face_match(
                "golfer_alpha",
                tmp,
                qc,
                replace(fit, faces=cast(Any, [[0, 1, 2], [0, 2]])),
                phys,
                phys,
                tex,
                s,
            ),
            id="run-ragged-faces",
        ),
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.solve_masked_canonical_delta(
                cast(Any, None), s
            ),
            id="solve-fit-none",
        ),
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.verify_appearance_only_parity(
                cast(Any, None), phys, s
            ),
            id="parity-baseline-none",
        ),
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.verify_appearance_only_parity(
                phys, cast(Any, 5), s
            ),
            id="parity-candidate-int",
        ),
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.write_staging_manifest(
                "golfer_alpha", tmp, cast(Any, None), s, False, None
            ),
            id="manifest-texture-none",
        ),
        pytest.param(
            lambda s, qc, fit, phys, tex, tmp: m.load_staging_orchestrator_settings(
                cast(Any, 5)
            ),
            id="settings-path-int",
        ),
    ],
)
def test_wrong_typed_arguments_raise_contract_error(
    tmp_path: Path, call: _WrongArgCall
) -> None:
    """Wrong-typed DTO/str/Path/array arguments map to FaceStagingContractError."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    with pytest.raises(m.FaceStagingContractError):
        call(s, qc, fit, phys, tex, tmp_path)


def test_texture_ref_string_fields_must_be_str(tmp_path: Path) -> None:
    """Non-str StagedTextureRef fields fail closed with the contract error."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    for fields in (
        {"sha256": 7},
        {"sha256": None},
        {"rel_posix_path": 5},
        {"rel_posix_path": ["albedo_lin.bin"]},
        {"color_space": 3},
        {"normal_source": ["canonical_cc0"]},
        {"license_spdx": None},
        {"byte_size": True},
        {"byte_size": "28"},
        {"byte_size": 28.0},
    ):
        with pytest.raises(m.FaceStagingContractError):
            m.run_staged_face_match(
                "golfer_alpha",
                tmp_path,
                qc,
                fit,
                phys,
                phys,
                replace(tex, **cast(Any, fields)),
                s,
            )


def test_non_scalar_or_float_nq_is_a_contract_error_not_numpy_value_error(
    tmp_path: Path,
) -> None:
    """A non-scalar/non-int nq raises FaceStagingContractError, never raw NumPy errors."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    for bad_nq in (np.array([52, 52]), 52.0, "52", None):
        bad = replace(phys, nq=cast(Any, bad_nq))
        with pytest.raises(m.FaceStagingContractError):
            m.verify_appearance_only_parity(bad, phys, s)


def test_settings_constructed_with_gate_disabling_values_fail_closed(
    tmp_path: Path,
) -> None:
    """Direct/replace construction validates settings like the JSON loader."""
    s, _, _, _, _ = _fixture(tmp_path)
    for fields in (
        {"physics_parity_atol": float("nan")},
        {"physics_parity_atol": "x"},
        {"ridge_lambda": float("inf")},
        {"ridge_lambda": "x"},
        {"max_vertex_delta_m": 10**400},
        {"skin_weight_sum_atol": -1.0},
        {"skin_weight_sum_atol": True},
        {"expected_nq": np.array([52, 52])},
        {"expected_nq": 52.0},
        {"forbidden_repo_subdirs": 5},
        {"forbidden_repo_subdirs": [5]},
        {"allowed_spdx_licenses": ()},
    ):
        with pytest.raises(m.FaceStagingContractError):
            replace(s, **cast(Any, fields))


def test_fit_axes_and_units_must_be_str(tmp_path: Path) -> None:
    """Array-wrapped or non-str axes/units fail closed, never leak NumPy errors."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    for fields in (
        {"axes": np.array(["z_up_rh"])},
        {"axes": np.array(["z_up_rh", "x"])},
        {"axes": 5},
        {"units": np.array(["SI_meters"])},
        {"units": None},
    ):
        with pytest.raises(m.FaceStagingContractError):
            m.run_staged_face_match(
                "golfer_alpha",
                tmp_path,
                qc,
                replace(fit, **cast(Any, fields)),
                phys,
                phys,
                tex,
                s,
            )


def _symlink_or_skip(
    link: Path, target: Path, *, target_is_directory: bool = False
) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except OSError:
        pytest.skip("symlinks unavailable")


def test_any_staging_dir_inside_the_repo_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-04: a staging dir anywhere under the repo root fails, even via a symlink."""
    (tmp_path / "out").mkdir()
    s, _, _, _, tex = _fixture(tmp_path / "out")
    fake_repo = tmp_path / "repo"
    raw = (tmp_path / "out" / "albedo_lin.bin").read_bytes()
    monkeypatch.setattr(m, "_ROOT", fake_repo)
    inside = [fake_repo, fake_repo / "docs" / "stage", fake_repo / "manuals" / "x"]
    for d in inside:
        d.mkdir(parents=True, exist_ok=True)
        (d / "albedo_lin.bin").write_bytes(raw)
        with pytest.raises(m.FaceStagingContractError, match="inside repo"):
            m.write_staging_manifest("golfer_alpha", d, tex, s, False, None)
        assert not (d / "MANIFEST.json").exists()
    out = m.write_staging_manifest(
        "golfer_alpha", tmp_path / "out", tex, s, False, None
    )
    assert out == (tmp_path / "out" / "MANIFEST.json").resolve()
    link = tmp_path / "link_to_docs"
    _symlink_or_skip(link, fake_repo / "docs" / "stage", target_is_directory=True)
    with pytest.raises(m.FaceStagingContractError, match="inside repo"):
        m.write_staging_manifest("golfer_alpha", link, tex, s, False, None)
    assert not (link / "MANIFEST.json").exists()


def test_non_finite_solver_output_fails_before_any_manifest(tmp_path: Path) -> None:
    """A finite but overflowing basis must not yield a non-finite fit or a manifest."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    big = replace(fit, shape_basis_m=fit.shape_basis_m * 1e200)
    with pytest.raises(m.FaceStagingContractError, match="non-finite"):
        m.solve_masked_canonical_delta(big, s)
    with pytest.raises(m.FaceStagingContractError, match="non-finite"):
        m.run_staged_face_match("golfer_alpha", tmp_path, qc, big, phys, phys, tex, s)
    assert not (tmp_path / "MANIFEST.json").exists()


def test_manifest_fallback_fields_are_validated(tmp_path: Path) -> None:
    """used_fallback is exactly bool; a non-empty reason is required iff it is True."""
    s, _, _, _, tex = _fixture(tmp_path)
    for used, reason in (
        ("yes", None),
        (np.bool_(True), "low_sface"),
        (1, "low_sface"),
        (True, None),
        (True, ""),
        (True, "   "),
        (True, object()),
        (False, "low_sface"),
        (False, object()),
    ):
        with pytest.raises(m.FaceStagingContractError, match="fallback"):
            m.write_staging_manifest(
                "golfer_alpha", tmp_path, tex, s, cast(Any, used), cast(Any, reason)
            )
        assert not (tmp_path / "MANIFEST.json").exists()
    ok = m.write_staging_manifest("golfer_alpha", tmp_path, tex, s, True, "low_sface")
    man = json.loads(ok.read_text(encoding="utf-8"))
    assert man["used_fallback"] is True and man["fallback_reason"] == "low_sface"


def test_complex_arrays_are_refused_not_silently_cast(tmp_path: Path) -> None:
    """A complex fit or physics array must fail closed, not lose its imaginary part."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    err = m.FaceStagingContractError
    for bad_fit in (
        replace(fit, shape_basis_m=cast(Any, fit.shape_basis_m + 5j)),
        replace(fit, v_base_m=cast(Any, fit.v_base_m + 1e9j)),
        replace(fit, falloff_mask=fit.falloff_mask.astype(np.complex128)),
    ):
        with pytest.raises(err, match="complex"):
            m.run_staged_face_match(
                "golfer_alpha", tmp_path, qc, bad_fit, phys, phys, tex, s
            )
        assert not (tmp_path / "MANIFEST.json").exists()
    for bad_phys in (
        replace(phys, body_mass_kg=cast(Any, phys.body_mass_kg + 1e6j)),
        replace(phys, jnt_range_rad=phys.jnt_range_rad.astype(np.complex64)),
        replace(phys, body_inertia_kgm2=cast(Any, complex(1, 0))),
    ):
        with pytest.raises(err, match="complex"):
            m.verify_appearance_only_parity(bad_phys, phys, s)


def test_texture_path_must_be_a_safe_relative_non_manifest_path(tmp_path: Path) -> None:
    """rel_posix_path is relative, has no empty/./.. parts and is never the manifest."""
    s, _, _, _, tex = _fixture(tmp_path)
    raw = b"clean-room-cc0-linear-albedo"
    (tmp_path / "MANIFEST.json").write_bytes(raw)
    abs_in_staging = (tmp_path / "albedo_lin.bin").as_posix()
    for rel in (
        "MANIFEST.json",
        "manifest.JSON",
        abs_in_staging,
        "./albedo_lin.bin",
        "sub//albedo_lin.bin",
        "C:albedo_lin.bin",
    ):
        with pytest.raises(m.FaceStagingContractError):
            m.write_staging_manifest(
                "golfer_alpha",
                tmp_path,
                replace(tex, rel_posix_path=rel),
                s,
                False,
                None,
            )
        assert (tmp_path / "MANIFEST.json").read_bytes() == raw
    (tmp_path / "MANIFEST.json").unlink()
    ok = m.write_staging_manifest("golfer_alpha", tmp_path, tex, s, False, None)
    man = json.loads(ok.read_text(encoding="utf-8"))
    assert man["texture"]["rel_posix_path"] == "albedo_lin.bin"
    assert (
        hashlib.sha256((tmp_path / "albedo_lin.bin").read_bytes()).hexdigest()
        == tex.sha256
    )
    (tmp_path / "MANIFEST.json").write_bytes(raw)
    _symlink_or_skip(tmp_path / "alias.bin", tmp_path / "MANIFEST.json")
    with pytest.raises(m.FaceStagingContractError):
        m.write_staging_manifest(
            "golfer_alpha",
            tmp_path,
            replace(tex, rel_posix_path="alias.bin"),
            s,
            False,
            None,
        )
    assert (tmp_path / "MANIFEST.json").read_bytes() == raw


def test_golfer_slug_with_trailing_newline_is_refused(tmp_path: Path) -> None:
    s, _, _, _, tex = _fixture(tmp_path)
    with pytest.raises(m.FaceStagingContractError, match="golfer_slug"):
        m.write_staging_manifest("golfer_alpha\n", tmp_path, tex, s, False, None)


def test_texture_path_must_not_name_the_manifest_temp_file(tmp_path: Path) -> None:
    """A texture that is the atomic-write temp file would be overwritten and lost."""
    s, _, _, _, tex = _fixture(tmp_path)
    raw = (tmp_path / "albedo_lin.bin").read_bytes()
    (tmp_path / "albedo_lin.bin").unlink()
    (tmp_path / ".MANIFEST.json.tmp").write_bytes(raw)
    for rel in (".MANIFEST.json.tmp", ".manifest.JSON.tmp"):
        with pytest.raises(m.FaceStagingContractError):
            m.write_staging_manifest(
                "golfer_alpha",
                tmp_path,
                replace(tex, rel_posix_path=rel),
                s,
                False,
                None,
            )
        assert (tmp_path / ".MANIFEST.json.tmp").read_bytes() == raw
        assert not (tmp_path / "MANIFEST.json").exists()
    (tmp_path / ".MANIFEST.json.tmp").unlink()
    (tmp_path / "albedo_lin.bin").write_bytes(raw)
    ok = m.write_staging_manifest("golfer_alpha", tmp_path, tex, s, False, None)
    man = json.loads(ok.read_text(encoding="utf-8"))
    assert man["texture"]["rel_posix_path"] == "albedo_lin.bin"


def test_symlink_unavailable_skips_only_symlink_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing symlink privilege skips only symlink checks; non-symlink checks still run."""

    def _deny_symlink(
        self: Path, target: Path, target_is_directory: bool = False
    ) -> None:
        raise OSError(1314, "A required privilege is not held by the client")

    monkeypatch.setattr(Path, "symlink_to", _deny_symlink)
    repo_case = tmp_path / "repo_case"
    repo_case.mkdir()
    with pytest.raises(pytest.skip.Exception, match="symlinks unavailable"):
        test_any_staging_dir_inside_the_repo_is_refused(repo_case, monkeypatch)
    assert (repo_case / "out" / "MANIFEST.json").is_file()

    tex_case = tmp_path / "tex_case"
    tex_case.mkdir()
    with pytest.raises(pytest.skip.Exception, match="symlinks unavailable"):
        test_texture_path_must_be_a_safe_relative_non_manifest_path(tex_case)
    assert (tex_case / "MANIFEST.json").is_file()


def test_bool_and_non_int_type_errors_are_contract_errors(tmp_path: Path) -> None:
    """Bool and non-int array rejections raise FaceStagingTypeError (both ContractError and TypeError)."""
    assert issubclass(m.FaceStagingTypeError, m.FaceStagingContractError)
    assert issubclass(m.FaceStagingTypeError, TypeError)
    s, qc, fit, phys, tex = _fixture(tmp_path)
    bad_inputs = (
        (replace(fit, v_base_m=fit.v_base_m.astype(bool)), phys),
        (replace(fit, faces=cast(Any, fit.faces.astype(bool))), phys),
        (replace(fit, faces=cast(Any, fit.faces.astype(np.float64))), phys),
        (fit, replace(phys, nq=cast(Any, True))),
    )
    for bad_fit, bad_phys in bad_inputs:
        with pytest.raises(m.FaceStagingContractError):
            m.run_staged_face_match(
                "golfer_alpha", tmp_path, qc, bad_fit, phys, bad_phys, tex, s
            )
