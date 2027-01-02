"""Scoped-tag .osim XML reader shared by the OpenSim parity gates (Refs #15793).

OpenSim writes C++ scoped class names as XML tags (for example
``HuntCrossleyForce::ContactParametersSet``). A namespace-aware XML parser
rejects the double colon as an invalid token, which is a false positive rather
than a broken model. This reader disables namespace processing while keeping
defusedxml's DTD, entity and external-reference guards, then rebuilds the DOM
through ``defusedxml.ElementTree``'s TreeBuilder so callers keep the usual
ElementTree ``find``/``findtext``/``findall``/``attrib`` API.
"""

from __future__ import annotations

from pyexpat import ExpatError
from typing import Any

import defusedxml.ElementTree as ET
from defusedxml.common import DefusedXmlException
from defusedxml.expatbuilder import parseString

__all__ = ["OsimXmlSyntaxError", "parse_osim_xml"]


class OsimXmlSyntaxError(ValueError):
    """Malformed .osim XML syntax carrying expat line/column diagnostics."""

    def __init__(self, message: str, line: int, column: int) -> None:
        super().__init__(message)
        self.line = line
        self.column = column


def _feed_dom(node: Any, builder: Any) -> None:
    """Replay one minidom element (scoped tags kept verbatim) into a TreeBuilder."""
    builder.start(node.tagName, dict(node.attributes.items()))
    for child in node.childNodes:
        if child.nodeType in (child.TEXT_NODE, child.CDATA_SECTION_NODE):
            builder.data(child.data)
        elif child.nodeType == child.ELEMENT_NODE:
            _feed_dom(child, builder)
    builder.end(node.tagName)


def parse_osim_xml(source: str | bytes) -> ET.Element:
    """Parse OpenSim XML with scoped tags into an ElementTree root element.

    Preconditions:
        ``source`` is XML text or encoded bytes.

    Raises:
        TypeError: ``source`` is neither ``str`` nor ``bytes``.
        DefusedXmlException: DTD, entity declarations or external references.
        OsimXmlSyntaxError: malformed XML; carries 1-based line and column.
    """
    if not isinstance(source, (str, bytes)):
        raise TypeError(f"source must be str or bytes: {type(source).__name__}")
    try:
        document = parseString(
            source,
            namespaces=False,
            forbid_dtd=True,
            forbid_entities=True,
            forbid_external=True,
        )
    except DefusedXmlException:
        raise
    except ExpatError as exc:
        line = exc.lineno if isinstance(exc.lineno, int) else 1
        column = exc.offset if isinstance(exc.offset, int) else 1
        raise OsimXmlSyntaxError(str(exc), max(1, line), max(1, column)) from exc
    root = document.documentElement
    if root is None:
        raise OsimXmlSyntaxError("Empty XML document", 1, 1)
    # defusedxml.ElementTree re-exports the TreeBuilder it uses internally as
    # the private alias ``_TreeBuilder``; it is the public stdlib TreeBuilder.
    builder = ET._TreeBuilder()
    _feed_dom(root, builder)
    return builder.close()
