"""Capability registry contract: schema access and validation (issue #18333)."""

from scripts.capability_registry.validator import (
    AREAS,
    SCHEMA_PATH,
    SURFACES,
    Finding,
    load_schema,
    validate_document,
    validate_registry,
)

__all__ = [
    "AREAS",
    "SCHEMA_PATH",
    "SURFACES",
    "Finding",
    "load_schema",
    "validate_document",
    "validate_registry",
]
