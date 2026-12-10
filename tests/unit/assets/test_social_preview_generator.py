"""Unit tests for the deterministic social-preview PNG generator (#16465)."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
BRANDING_DIR = REPO_ROOT / "assets" / "branding"
GENERATOR_PATH = BRANDING_DIR / "generate_social_preview.py"
SOURCE_PATH = BRANDING_DIR / "social_preview_source.tex"
CHECKED_IN_PNG = BRANDING_DIR / "social-preview-upstreamdrift.png"
EXPECTED_WIDTH = 1280
EXPECTED_HEIGHT = 640
ONE_MB_BYTES = 1_000_000

pytestmark = pytest.mark.unit


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "generate_social_preview", GENERATOR_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_checked_in_artifacts_exist() -> None:
    assert GENERATOR_PATH.is_file()
    assert SOURCE_PATH.is_file()
    assert CHECKED_IN_PNG.is_file()


def test_checked_in_png_dimensions_and_size() -> None:
    with Image.open(CHECKED_IN_PNG) as image:
        assert image.size == (EXPECTED_WIDTH, EXPECTED_HEIGHT)
        assert image.format == "PNG"
    assert CHECKED_IN_PNG.stat().st_size < ONE_MB_BYTES


def test_source_parses_to_complete_spec() -> None:
    generator = _load_generator()
    spec = generator.load_source(SOURCE_PATH)
    assert spec.title == "UpstreamDrift"
    assert spec.subtitle
    assert spec.tagline
    assert spec.math_text.startswith("$")
    assert spec.math_text.endswith("$")
    assert "\\times" in spec.math_text or "\\omega" in spec.math_text


def test_render_is_exact_size_under_limit_and_deterministic(
    tmp_path: Path,
) -> None:
    generator = _load_generator()
    spec = generator.load_source(SOURCE_PATH)
    first = generator.render(spec, tmp_path / "first.png")
    second = generator.render(spec, tmp_path / "second.png")
    for rendered in (first, second):
        with Image.open(rendered) as image:
            assert image.size == (EXPECTED_WIDTH, EXPECTED_HEIGHT)
        assert rendered.stat().st_size < ONE_MB_BYTES
    first_hash = hashlib.sha256(first.read_bytes()).hexdigest()
    second_hash = hashlib.sha256(second.read_bytes()).hexdigest()
    assert first_hash == second_hash


def test_load_source_rejects_incomplete_source(tmp_path: Path) -> None:
    generator = _load_generator()
    incomplete = tmp_path / "incomplete.tex"
    incomplete.write_text(
        "\\newcommand{\\SocialPreviewTitle}{UpstreamDrift}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SocialPreview"):
        generator.load_source(incomplete)


def test_render_rejects_empty_fields(tmp_path: Path) -> None:
    generator = _load_generator()
    spec = generator.load_source(SOURCE_PATH)
    bad = generator.SocialPreviewSpec(
        title="",
        subtitle=spec.subtitle,
        tagline=spec.tagline,
        math_text=spec.math_text,
    )
    with pytest.raises(ValueError, match="title"):
        generator.render(bad, tmp_path / "bad.png")
