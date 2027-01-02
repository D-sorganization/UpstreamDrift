# mypy: ignore-errors
"""Generation, conversion, validation, and parsing route handlers."""

from __future__ import annotations

import defusedxml.ElementTree as ET
from collections.abc import Callable
from typing import Any

from src.shared.python.model_generation.api.rest_api_contracts import (
    APIRequest,
    APIResponse,
)
from src.shared.python.model_generation.api.rest_api_support import (
    ensure_request,
    maybe_file_response,
    request_body,
    request_content,
)


def _parse_graph_entries(
    kind: str,
    entries: Any,
    factory: Callable[[dict[str, Any]], Any],
) -> tuple[list[Any] | None, APIResponse | None]:
    """Translate JSON graph entries, returning the first rejection as a 400.

    Each entry is delegated to the record's own ``from_dict`` so the
    dataclass stays the single source of truth for required fields;
    only the failure is translated (ported from Tools #6694).
    """
    if not isinstance(entries, list):
        return None, APIResponse.error(f"'{kind}s' must be a list")
    parsed: list[Any] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            return None, APIResponse.error(
                f"Invalid {kind} at index {index}: expected an object"
            )
        try:
            parsed.append(factory(entry))
        except KeyError as error:
            missing = error.args[0] if error.args else None
            return None, APIResponse.error(
                f"Invalid {kind} at index {index}: missing required field {missing!r}"
            )
        except (TypeError, ValueError) as error:
            return None, APIResponse.error(f"Invalid {kind} at index {index}: {error}")
    return parsed, None


class GenerationConversionRoutesMixin:
    """Route handlers for model generation and file-format conversion."""

    def generate_humanoid(self, request: APIRequest) -> APIResponse:
        """Generate a humanoid URDF from high-level body parameters."""
        from src.shared.python.model_generation.builders.parametric_builder import (
            ParametricBuilder,
        )

        body = request_body(ensure_request(request))
        robot_name = body.get("name", "humanoid")
        builder = ParametricBuilder(robot_name=robot_name)
        try:
            builder.set_parameters(
                height_m=body.get("height", 1.7),
                mass_kg=body.get("mass", 70.0),
                **body.get("proportions", {}),
            )
        except (TypeError, ValueError) as error:
            return APIResponse.error(f"Invalid generation parameters: {error}")
        builder.add_humanoid_segments()
        result = builder.build()
        if not result.success:
            return APIResponse.error(result.error_message or "Build failed")
        return maybe_file_response(
            request,
            content=result.urdf_xml,
            filename=f"{robot_name}.urdf",
            payload={
                "robot_name": robot_name,
                "links": len(result.links),
                "joints": len(result.joints),
                "urdf": result.urdf_xml,
            },
        )

    def generate_from_params(self, request: APIRequest) -> APIResponse:
        """Generate a URDF from explicit link and joint definitions."""
        from src.shared.python.model_generation.builders.manual_builder import (
            ManualBuilder,
        )
        from src.shared.python.model_generation.core.types import Joint, Link

        body = request_body(ensure_request(request))
        if "links" not in body:
            return APIResponse.error("Missing 'links' in request body")

        robot_name = body.get("name", "robot")
        links, failure = _parse_graph_entries(
            "link", body.get("links", []), Link.from_dict
        )
        if failure is not None:
            return failure
        joints, failure = _parse_graph_entries(
            "joint", body.get("joints", []), Joint.from_dict
        )
        if failure is not None:
            return failure

        builder = ManualBuilder(robot_name=robot_name)
        for link in links:
            builder.add_link(link)
        for joint in joints:
            builder.add_joint(joint)
        result = builder.build()
        if not result.success:
            return APIResponse.error(result.error_message or "Build failed")
        return maybe_file_response(
            request,
            content=result.urdf_xml,
            filename=f"{robot_name}.urdf",
            payload={
                "robot_name": robot_name,
                "links": len(result.links),
                "joints": len(result.joints),
                "urdf": result.urdf_xml,
            },
        )

    def convert_simscape_to_urdf(self, request: APIRequest) -> APIResponse:
        """Convert SimScape model content into URDF."""
        from src.shared.python.model_generation.converters.simscape import (
            ConversionConfig,
            SimscapeToURDFConverter,
        )

        ensure_request(request)
        body = request_body(request)
        content = request_content(request)
        if not content:
            return APIResponse.error("Missing model content or file")

        format_type = body.get("format", "mdl")
        if request.files.get("file") and (
            content.strip().startswith("<?xml") or content.strip().startswith("<")
        ):
            format_type = "xml"

        converter = SimscapeToURDFConverter(
            ConversionConfig(robot_name=body.get("robot_name", "converted_robot"))
        )
        result = converter.convert_string(content, format_type)
        if not result.success:
            return APIResponse.error("; ".join(result.errors), status_code=422)
        return maybe_file_response(
            request,
            content=result.urdf_string,
            filename=f"{result.robot_name}.urdf",
            payload={
                "success": True,
                "robot_name": result.robot_name,
                "links": len(result.links),
                "joints": len(result.joints),
                "warnings": result.warnings,
                "urdf": result.urdf_string,
            },
        )

    def convert_mjcf_to_urdf(self, request: APIRequest) -> APIResponse:
        """Convert MJCF content into URDF."""
        from src.shared.python.model_generation.converters.mjcf_converter import (
            MJCFConverter,
        )

        ensure_request(request)
        body = request_body(request)
        content = request_content(request)
        if not content:
            return APIResponse.error("Missing MJCF content")

        try:
            urdf_string = MJCFConverter().mjcf_string_to_urdf(content)
        # ET.ParseError subclasses SyntaxError, not ValueError, so malformed
        # XML used to escape this clause and surface as a generic 500.
        # Unparseable input is the client's error, not the server's.
        except (ET.ParseError, ValueError, KeyError, OSError) as error:
            return APIResponse.error(f"Conversion failed: {error}", 422)

        robot_name = body.get("robot_name", "converted")
        return maybe_file_response(
            request,
            content=urdf_string,
            filename=f"{robot_name}.urdf",
            payload={"urdf": urdf_string},
        )

    def convert_urdf_to_mjcf(self, request: APIRequest) -> APIResponse:
        """Convert URDF content into MJCF."""
        from src.shared.python.model_generation.converters.mjcf_converter import (
            MJCFConverter,
        )

        from src.shared.python.model_generation.converters.urdf_parser import URDFParser

        ensure_request(request)
        body = request_body(request)
        content = request_content(request)
        if not content:
            return APIResponse.error("Missing URDF content")

        try:
            model = URDFParser().parse_string(content)
            mjcf_string = MJCFConverter().urdf_to_mjcf(model)
        except (ET.ParseError, ValueError, KeyError, OSError) as error:
            return APIResponse.error(f"Conversion failed: {error}", 422)

        robot_name = body.get("robot_name", "converted")
        return maybe_file_response(
            request,
            content=mjcf_string,
            filename=f"{robot_name}.xml",
            content_type="application/xml",
            payload={"mjcf": mjcf_string},
        )

    def validate_urdf(self, request: APIRequest) -> APIResponse:
        """Validate URDF content and return structured validation messages."""
        from src.shared.python.model_generation.editor.text_editor import (
            URDFTextEditor,
            ValidationSeverity,
        )

        ensure_request(request)
        content = request_content(request)
        if not content:
            return APIResponse.error("Missing URDF content")

        editor = URDFTextEditor()
        editor.load_string(content)
        messages = editor.validate()
        error_count = sum(
            1 for message in messages if message.severity == ValidationSeverity.ERROR
        )
        warning_count = sum(
            1 for message in messages if message.severity == ValidationSeverity.WARNING
        )
        return APIResponse.ok(
            {
                "valid": error_count == 0,
                "error_count": error_count,
                "warning_count": warning_count,
                "messages": [
                    self._validation_message_payload(message) for message in messages
                ],
            }
        )

    def parse_urdf(self, request: APIRequest) -> APIResponse:
        """Parse URDF content and return a serializable model structure."""
        from src.shared.python.model_generation.converters.urdf_parser import URDFParser

        ensure_request(request)
        content = request_content(request)
        if not content:
            return APIResponse.error("Missing URDF content")

        try:
            model = URDFParser().parse_string(content)
        except (ET.ParseError, ValueError, KeyError, OSError) as error:
            return APIResponse.error(f"Parse failed: {error}", 422)

        root = model.get_root_link()
        return APIResponse.ok(
            {
                "name": model.name,
                "root_link": root.name if root else None,
                "links": [link.to_dict() for link in model.links],
                "joints": [joint.to_dict() for joint in model.joints],
                "materials": {
                    name: material.to_dict()
                    for name, material in model.materials.items()
                },
                "warnings": model.warnings,
            }
        )

    def _validation_message_payload(self, message: Any) -> dict[str, Any]:
        """Serialize text-editor validation messages."""
        return {
            "severity": message.severity.value,
            "line": message.line,
            "column": message.column,
            "message": message.message,
            "element": message.element,
        }
