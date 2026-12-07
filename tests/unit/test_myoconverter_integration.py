"""Tests for MyoConverter integration module.

Tests the OpenSim to MuJoCo model conversion interface and error handling.

Refactored to use shared engine availability module (DRY principle).
"""

from __future__ import annotations

import os
import sys
import types

# The fixtures below only build and write XML (Element/ElementTree.write); no
# untrusted document is ever parsed, so the defusedxml rule cannot apply here.
# nosemgrep: python.lang.security.use-defused-xml.use-defused-xml
import xml.etree.ElementTree as ET  # stdlib for Element/SubElement
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from src.shared.python.biomechanics.myoconverter_integration import (
    MyoConverter,
    install_myoconverter_instructions,
)


@pytest.fixture
def temp_osim_file(tmp_path) -> Path:
    """Create a temporary valid OpenSim file."""
    osim_path = tmp_path / "test_model.osim"

    # Create minimal valid OpenSim XML
    root = ET.Element("OpenSimDocument")
    tree = ET.ElementTree(root)
    tree.write(osim_path)

    return osim_path


@pytest.fixture
def temp_geometry_folder(tmp_path) -> Path:
    """Create a temporary geometry folder."""
    geom_path = tmp_path / "Geometry"
    geom_path.mkdir()
    return geom_path


@pytest.fixture
def temp_output_folder(tmp_path) -> Path:
    """Create a temporary output folder."""
    output_path = tmp_path / "output"
    return output_path


class TestMyoConverterInitialization:
    """Test MyoConverter initialization."""

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability"
    )
    def test_initialization_when_available(self, mock_check) -> None:
        """Test initialization when myoconverter is available."""
        mock_check.return_value = True

        converter = MyoConverter()

        assert converter.myoconverter_available is True
        mock_check.assert_called_once()

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability"
    )
    def test_initialization_when_unavailable(self, mock_check, caplog) -> None:
        """Test initialization when myoconverter is not available."""
        mock_check.return_value = False

        with caplog.at_level("WARNING"):
            converter = MyoConverter()

        assert converter.myoconverter_available is False
        assert "MyoConverter not available" in caplog.text


class TestCheckAvailability:
    """Test _check_availability method."""

    def test_availability_when_installed(self) -> None:
        """Test that check returns True when myoconverter can be imported."""
        with patch("builtins.__import__") as mock_import:
            # Mock successful import
            mock_import.return_value = MagicMock()

            converter = MyoConverter()
            # The actual check happens in __init__
            assert isinstance(converter.myoconverter_available, bool)

    def test_availability_when_not_installed(self) -> None:
        """Test that check returns False when import fails."""
        with patch(
            "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
            return_value=False,
        ):
            converter = MyoConverter()
            assert converter.myoconverter_available is False


class TestValidateInputs:
    """Test _validate_inputs method."""

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_valid_inputs(
        self, mock_check, temp_osim_file, temp_geometry_folder, temp_output_folder
    ) -> None:
        """Test validation with valid inputs."""
        converter = MyoConverter()

        # Should not raise any exception
        converter._validate_inputs(
            temp_osim_file, temp_geometry_folder, temp_output_folder
        )

        # Output folder should be created
        assert temp_output_folder.exists()

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_missing_osim_file(
        self, mock_check, temp_geometry_folder, temp_output_folder
    ) -> None:
        """Test validation with missing osim file."""
        converter = MyoConverter()
        missing_file = Path("/nonexistent/model.osim")

        with pytest.raises(FileNotFoundError, match="OpenSim model file not found"):
            converter._validate_inputs(
                missing_file, temp_geometry_folder, temp_output_folder
            )

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_wrong_file_extension(
        self, mock_check, tmp_path, temp_geometry_folder, temp_output_folder
    ) -> None:
        """Test validation with wrong file extension."""
        converter = MyoConverter()
        wrong_file = tmp_path / "model.txt"
        wrong_file.touch()

        with pytest.raises(ValueError, match="Expected .osim file"):
            converter._validate_inputs(
                wrong_file, temp_geometry_folder, temp_output_folder
            )

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_invalid_xml(
        self, mock_check, tmp_path, temp_geometry_folder, temp_output_folder
    ) -> None:
        """Test validation with invalid XML file."""
        converter = MyoConverter()

        # Create file with invalid XML
        invalid_file = tmp_path / "invalid.osim"
        invalid_file.write_text("This is not XML")

        with pytest.raises(ValueError, match="Failed to parse OpenSim XML"):
            converter._validate_inputs(
                invalid_file, temp_geometry_folder, temp_output_folder
            )

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_wrong_root_element(
        self, mock_check, tmp_path, temp_geometry_folder, temp_output_folder
    ) -> None:
        """Test validation with wrong root element."""
        converter = MyoConverter()

        # Create XML with wrong root
        wrong_root_file = tmp_path / "wrong.osim"
        root = ET.Element("WrongRoot")
        tree = ET.ElementTree(root)
        tree.write(wrong_root_file)

        with pytest.raises(ValueError, match="Invalid OpenSim file"):
            converter._validate_inputs(
                wrong_root_file, temp_geometry_folder, temp_output_folder
            )

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_missing_geometry_folder_warning(
        self, mock_check, temp_osim_file, temp_output_folder, caplog
    ) -> None:
        """Test that missing geometry folder generates warning."""
        converter = MyoConverter()
        missing_geom = Path("/nonexistent/geometry")

        with caplog.at_level("WARNING"):
            converter._validate_inputs(temp_osim_file, missing_geom, temp_output_folder)

        assert "Geometry folder not found" in caplog.text


class TestConvertOsimToMujoco:
    """Test convert_osim_to_mujoco method."""

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_raises_error_when_unavailable(
        self, mock_check, temp_osim_file, temp_geometry_folder, temp_output_folder
    ) -> None:
        """Test that conversion raises error when myoconverter not available."""
        converter = MyoConverter()

        with pytest.raises(RuntimeError, match="MyoConverter not installed"):
            converter.convert_osim_to_mujoco(
                temp_osim_file, temp_geometry_folder, temp_output_folder
            )


class TestHandleConversionError:
    """Test _handle_conversion_error method."""

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_geometry_error_handling(
        self, mock_check, temp_osim_file, temp_geometry_folder
    ) -> None:
        """Test handling of geometry-related errors."""
        converter = MyoConverter()
        error = Exception("mesh file not found")

        with pytest.raises(RuntimeError, match="geometry/mesh issues"):
            converter._handle_conversion_error(
                error, temp_osim_file, temp_geometry_folder
            )

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_muscle_error_handling(
        self, mock_check, temp_osim_file, temp_geometry_folder
    ) -> None:
        """Test handling of muscle-related errors."""
        converter = MyoConverter()
        error = Exception("muscle path point invalid")

        with pytest.raises(RuntimeError, match="muscle configuration"):
            converter._handle_conversion_error(
                error, temp_osim_file, temp_geometry_folder
            )

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_constraint_error_handling(
        self, mock_check, temp_osim_file, temp_geometry_folder
    ) -> None:
        """Test handling of constraint-related errors."""
        converter = MyoConverter()
        error = Exception("constraint violation detected")

        with pytest.raises(RuntimeError, match="constraints"):
            converter._handle_conversion_error(
                error, temp_osim_file, temp_geometry_folder
            )

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_generic_error_handling(
        self, mock_check, temp_osim_file, temp_geometry_folder
    ) -> None:
        """Test handling of generic errors."""
        converter = MyoConverter()
        error = Exception("unknown error occurred")

        with pytest.raises(RuntimeError, match="Model conversion failed"):
            converter._handle_conversion_error(
                error, temp_osim_file, temp_geometry_folder
            )


class TestLoadConvertedModelKeyframe:
    """Test load_converted_model_keyframe method."""

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_generates_valid_code(self, mock_check, tmp_path) -> None:
        """Test that generated code contains required elements."""
        converter = MyoConverter()
        model_path = tmp_path / "model.xml"

        code = converter.load_converted_model_keyframe(model_path)

        assert "import mujoco" in code
        assert "MjModel.from_xml_path" in code
        assert "mj_resetDataKeyframe" in code
        assert str(model_path) in code

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_code_is_string(self, mock_check, tmp_path) -> None:
        """Test that return type is string."""
        converter = MyoConverter()
        model_path = tmp_path / "model.xml"

        code = converter.load_converted_model_keyframe(model_path)

        assert isinstance(code, str)


class TestGetExampleModels:
    """Test get_example_models method."""

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_myoconverter_integration_returns_dict(self, mock_check) -> None:
        """Test that method returns a dictionary."""
        converter = MyoConverter()
        models = converter.get_example_models()

        assert isinstance(models, dict)

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_contains_known_models(self, mock_check) -> None:
        """Test that dictionary contains expected model keys."""
        converter = MyoConverter()
        models = converter.get_example_models()

        expected_models = ["tug_of_war", "simple_arm", "gait_2d", "gait_3d"]
        for model_name in expected_models:
            assert model_name in models

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_urls_are_strings(self, mock_check) -> None:
        """Test that all URLs are strings."""
        converter = MyoConverter()
        models = converter.get_example_models()

        for url in models.values():
            assert isinstance(url, str)
            assert url.startswith("https://")


class TestValidateConversion:
    """Test validate_conversion method."""

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_validation_passes_when_files_exist(
        self, mock_check, temp_osim_file, tmp_path
    ) -> None:
        """Test validation passes when both files exist."""
        converter = MyoConverter()
        mujoco_xml = tmp_path / "converted.xml"
        mujoco_xml.touch()

        result = converter.validate_conversion(mujoco_xml, temp_osim_file)

        assert result is True

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_validation_fails_when_mujoco_missing(
        self, mock_check, temp_osim_file
    ) -> None:
        """Test validation fails when MuJoCo file missing."""
        converter = MyoConverter()
        missing_xml = Path("/nonexistent/model.xml")

        result = converter.validate_conversion(missing_xml, temp_osim_file)

        assert result is False

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_validation_fails_when_osim_missing(self, mock_check, tmp_path) -> None:
        """Test validation fails when OpenSim file missing."""
        converter = MyoConverter()
        mujoco_xml = tmp_path / "model.xml"
        mujoco_xml.touch()
        missing_osim = Path("/nonexistent/model.osim")

        result = converter.validate_conversion(mujoco_xml, missing_osim)

        assert result is False


class TestInstallMyoconverterInstructions:
    """Test install_myoconverter_instructions function."""

    def test_myoconverter_integration_returns_string(self) -> None:
        """Test that function returns a string."""
        instructions = install_myoconverter_instructions()
        assert isinstance(instructions, str)

    def test_contains_installation_info(self) -> None:
        """Test that instructions contain key information."""
        instructions = install_myoconverter_instructions()

        assert "conda install" in instructions
        assert "myoconverter" in instructions
        assert "Docker" in instructions
        assert "Linux" in instructions

    def test_contains_verification_step(self) -> None:
        """Test that instructions include verification."""
        instructions = install_myoconverter_instructions()

        assert "import myoconverter" in instructions

    def test_contains_documentation_link(self) -> None:
        """Test that instructions include documentation link."""
        instructions = install_myoconverter_instructions()

        assert "https://" in instructions
        assert "myoconverter" in instructions.lower()


class TestEdgeCases:
    """Test edge cases and error conditions."""

    @patch(
        "src.shared.python.biomechanics.myoconverter_integration.MyoConverter._check_availability",
        return_value=False,
    )
    def test_output_folder_created_if_missing(
        self, mock_check, temp_osim_file, temp_geometry_folder, tmp_path
    ) -> None:
        """Test that output folder is created if it doesn't exist."""
        converter = MyoConverter()
        output_folder = tmp_path / "new_folder" / "subfolder"

        converter._validate_inputs(temp_osim_file, temp_geometry_folder, output_folder)

        assert output_folder.exists()


def _touch_xml(path: Path) -> Path:
    """Write a placeholder MuJoCo XML at *path* and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("<mujoco/>", encoding="utf-8")
    return path


@pytest.mark.unit
class TestFindConvertedXml:
    """_find_converted_xml must return the final model, not the first match.

    MyoConverter writes one ``*_cvt<N>.xml`` per pipeline step, so the highest
    numbered step is the documented final model. ``Path.glob`` returns entries
    in filesystem order, which lets an intermediate step mask the final model.
    """

    def test_final_step_wins_over_intermediate(self, tmp_path) -> None:
        """An intermediate cvt1 must not be returned when cvt3 exists."""
        output = tmp_path / "output"
        _touch_xml(output / "model_cvt1.xml")
        final = _touch_xml(output / "model_cvt3.xml")

        assert MyoConverter._find_converted_xml(output) == final

    def test_final_step_wins_when_it_sorts_after_the_intermediate(
        self, tmp_path
    ) -> None:
        """Guards the alphabetical-glob case where the intermediate sorts first."""
        output = tmp_path / "output"
        _touch_xml(output / "aaa_cvt2.xml")
        final = _touch_xml(output / "zzz_cvt3.xml")

        assert MyoConverter._find_converted_xml(output) == final

    def test_step_numbers_compare_numerically(self, tmp_path) -> None:
        """Step 10 is later than step 2 even though it sorts before it by name."""
        output = tmp_path / "output"
        final = _touch_xml(output / "model_cvt10.xml")
        _touch_xml(output / "model_cvt2.xml")

        assert MyoConverter._find_converted_xml(output) == final

    def test_result_is_independent_of_creation_order(self, tmp_path) -> None:
        """The same folder content yields the same model in either write order."""
        forward = tmp_path / "forward"
        _touch_xml(forward / "model_cvt1.xml")
        _touch_xml(forward / "model_cvt3.xml")
        reverse = tmp_path / "reverse"
        _touch_xml(reverse / "model_cvt3.xml")
        _touch_xml(reverse / "model_cvt1.xml")

        first = MyoConverter._find_converted_xml(forward).name
        second = MyoConverter._find_converted_xml(reverse).name

        assert first == second == "model_cvt3.xml"

    def test_highest_available_step_returned_when_final_missing(self, tmp_path) -> None:
        """With no step 3, the furthest completed step is the best available."""
        output = tmp_path / "output"
        _touch_xml(output / "model_cvt1.xml")
        furthest = _touch_xml(output / "model_cvt2.xml")

        assert MyoConverter._find_converted_xml(output) == furthest

    def test_unnumbered_file_alone_is_still_found(self, tmp_path) -> None:
        """A single unnumbered *_cvt*.xml stays usable for backward compat."""
        output = tmp_path / "output"
        only = _touch_xml(output / "model_cvt.xml")

        assert MyoConverter._find_converted_xml(output) == only

    def test_unnumbered_file_does_not_mask_numbered_model(self, tmp_path) -> None:
        """A stray unnumbered *_cvt*.xml must not hide a completed pipeline."""
        output = tmp_path / "output"
        _touch_xml(output / "model_cvt.xml")
        final = _touch_xml(output / "model_cvt3.xml")

        assert MyoConverter._find_converted_xml(output) == final

    def test_directory_matching_pattern_is_ignored(self, tmp_path) -> None:
        """A folder named like a model is not returned as the converted file."""
        output = tmp_path / "output"
        _touch_xml(output / "model_cvt2.xml")
        (output / "model_cvt9.xml").mkdir()

        assert MyoConverter._find_converted_xml(output).name == "model_cvt2.xml"

    def test_raises_when_no_output_present(self, tmp_path) -> None:
        """An empty output folder still raises the troubleshooting error."""
        output = tmp_path / "output"
        output.mkdir()

        with pytest.raises(RuntimeError, match="no output XML file found"):
            MyoConverter._find_converted_xml(output)


@pytest.mark.unit
class TestConversionReturnsFinalModel:
    """The public conversion path must hand back the final model."""

    def test_convert_osim_to_mujoco_returns_final_step(
        self,
        temp_osim_file,
        temp_geometry_folder,
        temp_output_folder,
    ) -> None:
        """A pipeline run that leaves intermediates returns the highest step."""

        class _FakePipeline:
            def __init__(self, _osim: str, _geom: str, out: str, **_cfg) -> None:
                output = Path(out)
                for step in (1, 2, 3):
                    _touch_xml(output / f"test_model_cvt{step}.xml")

        pipeline_module = types.ModuleType("myoconverter.O2MPipeline")
        pipeline_module.O2MPipeline = _FakePipeline  # type: ignore[attr-defined]

        with (
            patch(
                "src.shared.python.biomechanics.myoconverter_integration."
                "MyoConverter._check_availability",
                return_value=True,
            ),
            patch.dict(
                sys.modules,
                {
                    "myoconverter": types.ModuleType("myoconverter"),
                    "myoconverter.O2MPipeline": pipeline_module,
                },
            ),
        ):
            converter = MyoConverter()
            result = converter.convert_osim_to_mujoco(
                temp_osim_file, temp_geometry_folder, temp_output_folder
            )

        assert result == temp_output_folder / "test_model_cvt3.xml"


def _age(path: Path) -> Path:
    """Backdate *path* so it reads as left over from an earlier run."""
    stale_ns = path.stat().st_mtime_ns - 10_000_000_000
    os.utime(path, ns=(stale_ns, stale_ns))
    return path


def _run_conversion(
    osim_file: Path, geometry_folder: Path, output_folder: Path, pipeline: type
) -> Path | None:
    """Run ``convert_osim_to_mujoco`` against a fake O2MPipeline class."""
    pipeline_module = types.ModuleType("myoconverter.O2MPipeline")
    pipeline_module.O2MPipeline = pipeline  # type: ignore[attr-defined]
    with (
        patch(
            "src.shared.python.biomechanics.myoconverter_integration."
            "MyoConverter._check_availability",
            return_value=True,
        ),
        patch.dict(
            sys.modules,
            {
                "myoconverter": types.ModuleType("myoconverter"),
                "myoconverter.O2MPipeline": pipeline_module,
            },
        ),
    ):
        return MyoConverter().convert_osim_to_mujoco(
            osim_file, geometry_folder, output_folder
        )


@pytest.mark.unit
class TestReusedOutputFolderIsolation:
    """A reused output folder must never leak a previous run's model (#16348)."""

    def test_stale_higher_step_does_not_mask_this_runs_output(
        self, temp_osim_file, temp_geometry_folder, temp_output_folder
    ) -> None:
        """Only this run's files are candidates, even if a stale step is higher."""
        _age(_touch_xml(temp_output_folder / "previous_model_cvt3.xml"))

        class _FakePipeline:
            def __init__(self, _osim: str, _geom: str, out: str, **_cfg) -> None:
                _touch_xml(Path(out) / "current_model_cvt2.xml")

        result = _run_conversion(
            temp_osim_file, temp_geometry_folder, temp_output_folder, _FakePipeline
        )

        assert result == temp_output_folder / "current_model_cvt2.xml"

    def test_stale_output_alone_is_not_reported_as_success(
        self, temp_osim_file, temp_geometry_folder, temp_output_folder
    ) -> None:
        """A run that writes nothing must fail rather than return old output."""
        _age(_touch_xml(temp_output_folder / "previous_model_cvt3.xml"))

        class _SilentPipeline:
            def __init__(self, _osim: str, _geom: str, _out: str, **_cfg) -> None:
                return None

        with pytest.raises(RuntimeError, match="no output XML file found"):
            _run_conversion(
                temp_osim_file,
                temp_geometry_folder,
                temp_output_folder,
                _SilentPipeline,
            )

    def test_rewritten_file_with_same_name_counts_as_this_runs_output(
        self, temp_osim_file, temp_geometry_folder, temp_output_folder
    ) -> None:
        """Re-converting the same model overwrites its file; that is fresh output."""
        reused = _age(_touch_xml(temp_output_folder / "test_model_cvt3.xml"))

        class _RewritingPipeline:
            def __init__(self, _osim: str, _geom: str, out: str, **_cfg) -> None:
                _touch_xml(Path(out) / "test_model_cvt3.xml")

        result = _run_conversion(
            temp_osim_file,
            temp_geometry_folder,
            temp_output_folder,
            _RewritingPipeline,
        )

        assert result == reused

    def test_find_converted_xml_without_snapshot_is_unchanged(self, tmp_path) -> None:
        """Callers that pass no snapshot keep the original highest-step rule."""
        output = tmp_path / "output"
        final = _touch_xml(output / "model_cvt3.xml")

        assert MyoConverter._find_converted_xml(output) == final
