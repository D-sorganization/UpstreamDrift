"""AI Assistant Integration Layer for Golf Modeling Suite.

This package provides an agent-agnostic AI assistant architecture that
enables natural language interaction, guided workflows, and educational
content delivery for users of all skill levels.

Architecture:
    AgentInterfaceProtocol (AIP) <- Provider Adapters <- User's LLM
                |
                v
    ToolRegistry + EducationSystem
                |
                v
    Scientific Validator (enforces physics consistency)

Note:
    The ``WorkflowEngine`` and canned workflow definitions used to live in
    this package but were never wired into the GUI. They have been parked in
    ``drafts/workflow_engine/`` pending an explicit wiring decision — see
    issue #2760 and that directory's README for what full wiring would
    require.

Design Principles:
    1. Agent-Agnostic: Works with any LLM provider (OpenAI, Anthropic, Ollama)
    2. Zero Developer Cost: Users provide their own API keys
    3. Educational Focus: Teaches while executing
    4. Scientific Integrity: AI never bypasses validation
    5. Privacy-First: API keys in OS keyring, no data to developers

Example:
    >>> from shared.python.ai import ToolRegistry, EducationSystem
    >>> registry = ToolRegistry()
    >>> edu = EducationSystem()
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .education import EducationSystem, GlossaryEntry
    from .exceptions import (
        AIAuthenticationError,
        AICancelledError,
        AIConnectionError,
        AIError,
        AIIdleTimeoutError,
        AIProviderError,
        AIRateLimitError,
        AITimeoutError,
        AIUsageExhaustedError,
        ScientificValidationError,
        ToolExecutionError,
        WorkflowError,
    )
    from .memory_manager import (
        MemoryCandidate,
        MemoryManager,
        MemoryPathError,
        build_memory_prompt_section,
        extract_memory_candidates,
        load_agents_md,
    )
    from .tool_registry import (
        Tool,
        ToolCategory,
        ToolParameter,
        ToolRegistry,
        get_global_registry,
    )
    from .types import (
        AgentChunk,
        AgentResponse,
        ConversationContext,
        ExpertiseLevel,
        Message,
        ProviderCapabilities,
        ProviderCapability,
        ToolCall,
        ToolResult,
    )


# Mapping of exported name -> (module, attribute) for lazy resolution.
_LAZY: dict[str, tuple[str, str]] = {
    # education
    "EducationSystem": (".education", "EducationSystem"),
    "GlossaryEntry": (".education", "GlossaryEntry"),
    # exceptions
    "AIAuthenticationError": (".exceptions", "AIAuthenticationError"),
    "AICancelledError": (".exceptions", "AICancelledError"),
    "AIConnectionError": (".exceptions", "AIConnectionError"),
    "AIError": (".exceptions", "AIError"),
    "AIIdleTimeoutError": (".exceptions", "AIIdleTimeoutError"),
    "AIProviderError": (".exceptions", "AIProviderError"),
    "AIRateLimitError": (".exceptions", "AIRateLimitError"),
    "AITimeoutError": (".exceptions", "AITimeoutError"),
    "AIUsageExhaustedError": (".exceptions", "AIUsageExhaustedError"),
    "ScientificValidationError": (".exceptions", "ScientificValidationError"),
    "ToolExecutionError": (".exceptions", "ToolExecutionError"),
    "WorkflowError": (".exceptions", "WorkflowError"),
    # memory_manager
    "MemoryCandidate": (".memory_manager", "MemoryCandidate"),
    "MemoryManager": (".memory_manager", "MemoryManager"),
    "MemoryPathError": (".memory_manager", "MemoryPathError"),
    "build_memory_prompt_section": (".memory_manager", "build_memory_prompt_section"),
    "extract_memory_candidates": (".memory_manager", "extract_memory_candidates"),
    "load_agents_md": (".memory_manager", "load_agents_md"),
    # tool_registry
    "Tool": (".tool_registry", "Tool"),
    "ToolCategory": (".tool_registry", "ToolCategory"),
    "ToolParameter": (".tool_registry", "ToolParameter"),
    "ToolRegistry": (".tool_registry", "ToolRegistry"),
    "get_global_registry": (".tool_registry", "get_global_registry"),
    # types
    "AgentChunk": (".types", "AgentChunk"),
    "AgentResponse": (".types", "AgentResponse"),
    "ConversationContext": (".types", "ConversationContext"),
    "ExpertiseLevel": (".types", "ExpertiseLevel"),
    "Message": (".types", "Message"),
    "ProviderCapabilities": (".types", "ProviderCapabilities"),
    "ProviderCapability": (".types", "ProviderCapability"),
    "ToolCall": (".types", "ToolCall"),
    "ToolResult": (".types", "ToolResult"),
}


def __getattr__(name: str) -> Any:
    """PEP 562 lazy attribute resolution for heavy submodule symbols."""
    if name in _LAZY:
        mod_path, attr = _LAZY[name]
        import importlib

        mod = importlib.import_module(mod_path, package=__name__)
        value = getattr(mod, attr)
        # Cache in module globals for subsequent fast access.
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Types
    "AgentChunk",
    "AgentResponse",
    "ConversationContext",
    "ExpertiseLevel",
    "Message",
    "ProviderCapabilities",
    "ProviderCapability",
    "ToolCall",
    "ToolResult",
    # Tool Registry
    "Tool",
    "ToolCategory",
    "ToolParameter",
    "ToolRegistry",
    "get_global_registry",
    # Education
    "EducationSystem",
    "GlossaryEntry",
    # Exceptions
    "AIError",
    "AIProviderError",
    "AIAuthenticationError",
    "AICancelledError",
    "AIConnectionError",
    "AIIdleTimeoutError",
    "AIRateLimitError",
    "AITimeoutError",
    "AIUsageExhaustedError",
    "ScientificValidationError",
    "WorkflowError",
    "ToolExecutionError",
    # Memory
    "MemoryCandidate",
    "MemoryManager",
    "MemoryPathError",
    "build_memory_prompt_section",
    "extract_memory_candidates",
    "load_agents_md",
]

__version__ = "0.1.0"
