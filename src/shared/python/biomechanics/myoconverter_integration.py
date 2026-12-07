"""MyoConverter integration for OpenSim <-> MuJoCo conversion.

This module provides a Python interface to MyoConverter for converting
OpenSim musculoskeletal models to MuJoCo format and vice versa.

MyoConverter Repository: https://github.com/MyoHub/myoconverter

Features:
- Convert OpenSim (.osim) models to MuJoCo (.xml) format
- Optimize muscle kinematics and kinetics
- Generate validation PDF reports
- Handle geometry and mesh files

Note: MyoConverter requires specific dependencies. Install via:
    conda install -c conda-forge myoconverter
    or follow Docker setup for Windows/MacOS
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.shared.python.data_io.io_utils import ensure_directory
from src.shared.python.logging_pkg.logging_config import get_logger

logger = get_logger(__name__)

#: Matches the MyoConverter pipeline step embedded in an output filename.
_CONVERSION_STEP_PATTERN = re.compile(r"_cvt(\d+)", re.IGNORECASE)


def _conversion_step(xml_file: Path) -> int:
    """Return the MyoConverter pipeline step encoded in *xml_file*'s name.

    MyoConverter writes one XML per conversion step (``model_cvt1.xml``,
    ``model_cvt2.xml``, ...), where the highest step is the final model.  A
    name without a parseable step sorts below every numbered model, so a
    stray ``model_cvt.xml`` can never mask a completed pipeline.

    Args:
        xml_file: Candidate converted MuJoCo XML path.

    Returns:
        The step number, or ``-1`` when the name carries none.
    """
    match = _CONVERSION_STEP_PATTERN.search(xml_file.stem)
    return int(match.group(1)) if match else -1


class MyoConverter:
    """Interface for OpenSim to MuJoCo model conversion."""

    def __init__(self) -> None:
        """Initialize MyoConverter interface."""
        self.myoconverter_available = self._check_availability()

        if not self.myoconverter_available:
            logger.warning(
                "MyoConverter not available. "
                "Install with: conda install -c conda-forge myoconverter"
            )

    def _check_availability(self) -> bool:
        """Check if myoconverter is installed.

        Returns:
            True if myoconverter is available, False otherwise
        """
        try:
            import myoconverter  # noqa: F401

            return True
        except ImportError:
            return False

    @staticmethod
    def _build_conversion_config(**kwargs: Any) -> dict[str, Any]:
        """Build the MyoConverter pipeline configuration with defaults."""
        default_config: dict[str, Any] = {
            "convert_steps": [1, 2, 3],
            "muscle_list": None,
            "osim_data_overwrite": True,
            "conversion": True,
            "validation": True,
            "speedy": False,
            "generate_pdf": True,
            "add_ground_geom": True,
            "treat_as_normal_path_point": False,
        }
        return {**default_config, **kwargs}

    @staticmethod
    def _snapshot_converted_xml(output_folder: Path) -> dict[Path, tuple[int, int]]:
        """Record the ``*_cvt*.xml`` files already present before a run.

        The snapshot lets :meth:`_find_converted_xml` ignore models left behind
        by an earlier conversion that used the same output folder (#16348).

        Args:
            output_folder: Folder the MyoConverter pipeline will write to.

        Returns:
            Map of each existing ``*_cvt*.xml`` to its ``(mtime_ns, size)``.
        """
        return {
            entry: (stat.st_mtime_ns, stat.st_size)
            for entry in output_folder.glob("*_cvt*.xml")
            if entry.is_file()
            for stat in (entry.stat(),)
        }

    @staticmethod
    def _find_converted_xml(
        output_folder: Path,
        preexisting: dict[Path, tuple[int, int]] | None = None,
    ) -> Path:
        """Locate the final converted MuJoCo XML in the output folder.

        Selection is by conversion step rather than by glob order:
        ``Path.glob`` yields entries in filesystem order, so an intermediate
        ``*_cvt1*.xml`` would otherwise be handed back instead of the
        documented final model.

        Args:
            output_folder: Folder written by the MyoConverter pipeline.
            preexisting: Optional :meth:`_snapshot_converted_xml` taken before
                the run. A file whose ``(mtime_ns, size)`` is unchanged was
                not written by this run and is not a candidate, so a reused
                output folder cannot hand back an earlier model.

        Returns:
            The ``*_cvt*.xml`` with the highest step number; ties are broken
            by name so the result is reproducible across filesystems.

        Raises:
            RuntimeError: If the folder holds no convertible output XML.
        """
        before = preexisting or {}
        candidates = [
            entry
            for entry in output_folder.glob("*_cvt*.xml")
            if entry.is_file()
            and before.get(entry) != (entry.stat().st_mtime_ns, entry.stat().st_size)
        ]
        if candidates:
            return max(
                candidates,
                key=lambda entry: (_conversion_step(entry), entry.name),
            )
        raise RuntimeError(
            "Conversion completed but no output XML file found\\n"
            f"Expected file pattern: *_cvt*.xml in {output_folder}\\n"
            "\\nPossible causes:\\n"
            "1. Conversion failed silently (check logs)\\n"
            "2. Output folder permissions issue\\n"
            "3. Disk space exhausted"
        )

    def convert_osim_to_mujoco(
        self,
        osim_file: Path,
        geometry_folder: Path,
        output_folder: Path,
        **kwargs: Any,
    ) -> Path | None:
        """Convert OpenSim model to MuJoCo format with comprehensive error handling.

        Args:
            osim_file: Path to OpenSim .osim model file
            geometry_folder: Path to folder containing geometry/mesh files
            output_folder: Path to output folder for converted model
            **kwargs: Additional configuration options:
                - convert_steps: List of conversion steps [1, 2, 3]
                - muscle_list: List of specific muscles to optimize (None for all)
                - osim_data_overwrite: Overwrite OpenSim model state files
                - conversion: Perform 'Cvt#' conversion process
                - validation: Perform 'Vlt#' validation process
                - speedy: Reduce checking notes to increase speed
                - generate_pdf: Generate validation PDF report
                - add_ground_geom: Add ground geometry to model
                - treat_as_normal_path_point: Use constraints for moving path points

        Returns:
            Path to converted MuJoCo XML file, or None if conversion failed

        Raises:
            RuntimeError: If conversion fails with detailed troubleshooting guidance
        """
        if not self.myoconverter_available:
            raise RuntimeError(
                "MyoConverter not installed\\n"
                "\\nInstallation instructions:\\n"
                "  Linux: conda install -c conda-forge myoconverter\\n"
                "  Windows/Mac: Use Docker (see docs/myoconverter_setup.md)\\n"
                "\\nVerify installation: python -c 'import myoconverter'"
            )

        self._validate_inputs(osim_file, geometry_folder, output_folder)

        try:
            from myoconverter.O2MPipeline import O2MPipeline

            config = self._build_conversion_config(**kwargs)
            preexisting = self._snapshot_converted_xml(Path(output_folder))

            logger.info(f"Converting OpenSim model: {osim_file}")
            logger.info(f"Output folder: {output_folder}")

            try:
                O2MPipeline(
                    str(osim_file), str(geometry_folder), str(output_folder), **config
                )
            except (RuntimeError, ValueError, OSError) as e:
                self._handle_conversion_error(e, osim_file, geometry_folder)

            converted_file = self._find_converted_xml(Path(output_folder), preexisting)
            logger.info(f"Conversion successful: {converted_file}")
            return converted_file

        except ImportError as e:
            raise RuntimeError(
                f"Failed to import myoconverter: {e}\\n"
                "\\nThis should not happen if installation check passed.\\n"
                "Try reinstalling: conda install -c conda-forge myoconverter --force-reinstall"
            ) from e

    def _validate_inputs(
        self, osim_file: Path, geometry_folder: Path, output_folder: Path
    ) -> None:
        """Validate input paths before conversion.

        Args:
            osim_file: OpenSim model file path
            geometry_folder: Geometry folder path
            output_folder: Output folder path

        Raises:
            FileNotFoundError: If inputs are invalid
            ValueError: If file format is incorrect
        """
        # Check osim file exists
        if not osim_file.exists():
            raise FileNotFoundError(
                f"OpenSim model file not found: {osim_file}\\n"
                "\\nEnsure the .osim file exists and path is correct.\\n"
                "Hint: Check for typos in file name or path."
            )

        # Check it's actually an .osim file
        if osim_file.suffix.lower() != ".osim":
            raise ValueError(
                f"Expected .osim file, got: {osim_file.suffix}\\n"
                f"File: {osim_file}\\n"
                "\\nMyoConverter requires OpenSim XML format (.osim extension)."
            )

        # Validate XML structure
        try:
            import defusedxml.ElementTree as ET

            tree = ET.parse(osim_file)
            root = tree.getroot()

            if root.tag != "OpenSimDocument":
                raise ValueError(
                    f"Invalid OpenSim file: root element is '{root.tag}', "
                    f"expected 'OpenSimDocument'\\n"
                    f"File: {osim_file}\\n"
                    "\\nThis file may be corrupted or not a valid OpenSim model.\\n"
                    "Try opening it in OpenSim GUI to validate."
                )
        except ET.ParseError as e:
            raise ValueError(
                f"Failed to parse OpenSim XML: {e}\\n"
                f"File: {osim_file}\\n"
                "\\nThe file appears to be corrupted.\\n"
                "Recommendations:\\n"
                "1. Try opening in OpenSim GUI to check for errors\\n"
                "2. Verify file wasn't truncated during download\\n"
                "3. Check file encoding (should be UTF-8)"
            ) from e

        # Check geometry folder exists
        if not geometry_folder.exists():
            logger.warning(
                f"Geometry folder not found: {geometry_folder}\\n"
                "Conversion may fail if model references mesh files.\\n"
                "Consider creating folder and adding required geometries."
            )

        # Create output folder if needed
        ensure_directory(output_folder)
        logger.info(f"Output folder ready: {output_folder}")

    def _handle_conversion_error(
        self, error: Exception, osim_file: Path, geometry_folder: Path
    ) -> None:
        """Handle conversion errors with troubleshooting guidance.

        Args:
            error: Exception from O2MPipeline
            osim_file: OpenSim model file
            geometry_folder: Geometry folder

        Raises:
            RuntimeError: With detailed troubleshooting information
        """
        error_msg = str(error).lower()

        # Categorize common errors (error patterns tested against myoconverter v0.4.0)
        # Note: If error messages change in future versions, update categorization logic
        if "mesh" in error_msg or "geometry" in error_msg:
            raise RuntimeError(
                f"Conversion failed due to geometry/mesh issues: {error}\\n"
                f"\\nTroubleshooting steps:\\n"
                f"1. Verify all mesh files exist in: {geometry_folder}\\n"
                f"2. Check mesh file formats (STL, OBJ supported)\\n"
                f"3. Ensure geometry paths in .osim match actual files\\n"
                f"4. Try opening model in OpenSim GUI to validate geometry\\n"
                f"\\nCommon fix: Download geometry from OpenSim model repository"
            ) from error
        if "muscle" in error_msg:
            raise RuntimeError(
                f"Conversion failed due to muscle configuration: {error}\\n"
                f"\\nTroubleshooting steps:\\n"
                f"1. Check for unsupported muscle types\\n"
                f"2. Verify muscle path points are valid\\n"
                f"3. Try converting with muscle_list=[] to skip muscle optimization\\n"
                f"4. Review muscle definitions in: {osim_file}"
            ) from error
        if "constraint" in error_msg:
            raise RuntimeError(
                f"Conversion failed due to constraints: {error}\\n"
                f"\\nTroubleshooting steps:\\n"
                f"1. Set treat_as_normal_path_point=True to use different constraint handling\\n"
                f"2. Check for complex kinematic constraints\\n"
                f"3. Simplify model or remove unsupported constraints"
            ) from error
        # Generic error
        raise RuntimeError(
            f"Model conversion failed: {error}\\n"
            f"\\nGeneral troubleshooting:\\n"
            f"1. Verify .osim file opens in OpenSim GUI\\n"
            f"2. Check for model compatibility with MyoConverter\\n"
            f"3. Review conversion logs for detailed error messages\\n"
            f"4. Try with speedy=True to skip some validation\\n"
            f"5. Consult: https://myoconverter.readthedocs.io/\\n"
            f"\\nIf issue persists, create an issue with the .osim file at:\\n"
            f"https://github.com/MyoHub/myoconverter/issues"
        ) from error

    def load_converted_model_keyframe(self, model_path: Path) -> str:
        """Generate Python code to load converted model with keyframe.

        MyoConverter models require loading a keyframe to initialize joint values
        that satisfy all joint/muscle path constraints.

        Args:
            model_path: Path to converted MuJoCo XML file

        Returns:
            Python code snippet as string
        """
        if model_path is None:
            raise ValueError("model_path must be provided")
        code = f"""import mujoco

# Load converted model
model = mujoco.MjModel.from_xml_path("{model_path}")
data = mujoco.MjData(model)

# IMPORTANT: Load the keyframe to initialize joint values
# This ensures all joint/muscle path constraints are met
mujoco.mj_resetDataKeyframe(model, data, 0)

# Now the model is ready for simulation
"""
        return code

    def get_example_models(self) -> dict[str, str]:
        """Get dictionary of example models converted with MyoConverter.

        Returns:
            Dictionary mapping model names to their GitHub URLs
        """
        base_url = "https://github.com/MyoHub/myoconverter/blob/main/models/mjc"

        return {
            "tug_of_war": f"{base_url}/TugOfWar/tugofwar_cvt3.xml",
            "simple_arm": "https://github.com/MyoHub/myo_sim/blob/main/elbow/myoelbow_2dof6muscles.xml",
            "single_leg": f"{base_url}/Leg6Dof9Musc/leg6dof9musc_cvt3.xml",
            "gait_2d": f"{base_url}/Gait10dof18musc/gait10dof18musc_cvt3.xml",
            "gait_3d": f"{base_url}/Gait2354Simbody/gait2354_cvt3.xml",
            "neck_model": f"{base_url}/Neck6D/neck6d_cvt3.xml",
        }

    def validate_conversion(self, mujoco_xml: Path, osim_file: Path) -> bool:
        """Validate a converted MuJoCo model against original OpenSim model.

        Args:
            mujoco_xml: Path to converted MuJoCo XML file
            osim_file: Path to original OpenSim .osim file

        Returns:
            True if validation passes, False otherwise
        """
        # This would require implementing validation logic
        # For now, just check if files exist
        if mujoco_xml is None:
            raise ValueError("mujoco_xml must be provided")
        if not mujoco_xml.exists():
            logger.error(f"MuJoCo file not found: {mujoco_xml}")
            return False

        if not osim_file.exists():
            logger.error(f"OpenSim file not found: {osim_file}")
            return False

        logger.info("Basic file validation passed")
        return True


def install_myoconverter_instructions() -> str:
    """Provide installation instructions for MyoConverter.

    Returns:
        Multi-line string with installation instructions
    """
    instructions = """
    MyoConverter Installation Instructions
    =====================================

    Linux (Recommended):
    -------------------
    conda create -n myoconv python=3.9
    conda activate myoconv
    conda install -c conda-forge myoconverter

    Windows/MacOS (Docker):
    -----------------------
    1. Install Docker Desktop
    2. Follow instructions at:
       https://github.com/MyoHub/myoconverter/blob/main/docker/README.md

    Verification:
    -------------
    python -c "import myoconverter; print('MyoConverter installed successfully!')"

    Documentation:
    --------------
    https://myoconverter.readthedocs.io/en/latest/

    Citation:
    ---------
    If you use MyoConverter, please cite:
    - Wang et al. (2022), "MyoSim: Fast and physiologically realistic MuJoCo models"
    - Ikkala & Hämäläinen (2022), "Converting biomechanical models from OpenSim to Mujoco"
    """
    return instructions
