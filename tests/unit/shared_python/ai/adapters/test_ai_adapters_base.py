"""Tests for the base AI adapter module."""

from collections.abc import Iterator

import pytest

from src.shared.python.ai.adapters.base import (
    BaseAgentAdapter,
    ToolDeclaration,
    tool_call_delta_entry,
)
from src.shared.python.ai.types import (
    AgentChunk,
    AgentResponse,
    ConversationContext,
    Message,
    ProviderCapabilities,
)

pytestmark = pytest.mark.unit


class DummyAdapter(BaseAgentAdapter):
    """A dummy adapter for testing the concrete methods of BaseAgentAdapter."""

    def send_message(
        self, message: str, context: ConversationContext, tools: list[ToolDeclaration]
    ) -> AgentResponse:
        return AgentResponse(content="test")

    def stream_response(
        self, message: str, context: ConversationContext, tools: list[ToolDeclaration]
    ) -> Iterator[AgentChunk]:
        yield AgentChunk(content="test")

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supported=frozenset(),
            max_tokens=4096,
            model_name="dummy-model",
            provider_name="dummy",
        )

    def validate_connection(self) -> tuple[bool, str]:
        return True, "OK"

    # `list_models` and `thinking_capabilities` became abstract in #5635 when
    # the shared chat dock grew Provider/Model/Thinking dropdowns. A test
    # double for the interface has to move with the interface.
    def list_models(self) -> list[str]:
        return ["dummy-model"]

    def thinking_capabilities(self) -> object:
        from src.shared.python.chat_contracts.models import (
            make_none_only_capabilities,
        )

        return make_none_only_capabilities(provider="dummy")


def test_tool_declaration_init() -> None:
    """Test ToolDeclaration initialization."""
    tool = ToolDeclaration(
        name="test_tool",
        description="A test tool",
        parameters={"prop1": "val1"},
        required=["prop1"],
    )
    assert tool.name == "test_tool"
    assert tool.description == "A test tool"
    assert tool.parameters == {"prop1": "val1"}
    assert tool.required == ["prop1"]

    # Test defaults
    tool2 = ToolDeclaration(name="test2", description="test2")
    assert tool2.parameters == {}
    assert tool2.required == []


def test_tool_declaration_openai_format() -> None:
    """Test converting ToolDeclaration to OpenAI format."""
    tool = ToolDeclaration(
        name="weather_tool",
        description="Get weather",
        parameters={"location": {"type": "string"}},
        required=["location"],
    )
    formatted = tool.to_openai_format()
    assert formatted == {
        "type": "function",
        "function": {
            "name": "weather_tool",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
    }


def test_tool_declaration_anthropic_format() -> None:
    """Test converting ToolDeclaration to Anthropic format."""
    tool = ToolDeclaration(
        name="calc_tool",
        description="Calculator",
        parameters={"expr": {"type": "string"}},
        required=["expr"],
    )
    formatted = tool.to_anthropic_format()
    assert formatted == {
        "name": "calc_tool",
        "description": "Calculator",
        "input_schema": {
            "type": "object",
            "properties": {"expr": {"type": "string"}},
            "required": ["expr"],
        },
    }


def test_format_messages_for_provider() -> None:
    """Test formatting conversation history."""
    adapter = DummyAdapter()

    context = ConversationContext()
    context.messages = [
        Message(role="user", content="hello"),
        Message(role="assistant", content="hi there", tool_call_id="call_123"),
    ]

    formatted = adapter.format_messages_for_provider(context, "next message")

    assert len(formatted) == 3
    assert formatted[0] == {"role": "user", "content": "hello"}
    assert formatted[1] == {
        "role": "assistant",
        "content": "hi there",
        "tool_call_id": "call_123",
    }
    assert formatted[2] == {"role": "user", "content": "next message"}


def test_build_system_prompt() -> None:
    """Test building a basic system prompt."""
    adapter = DummyAdapter()

    tools = [
        ToolDeclaration(name="tool1", description="desc1"),
        ToolDeclaration(name="tool2", description="desc2"),
    ]

    prompt = adapter.build_system_prompt(tools, expertise_level="expert")

    assert "You are an AI assistant" in prompt
    assert "expertise level: expert" in prompt
    assert "- tool1: desc1" in prompt
    assert "- tool2: desc2" in prompt
    assert "Guidelines:" in prompt


def test_tool_call_delta_entry_publishes_the_canonical_shape() -> None:
    """Every adapter streams fragments under the one key set the panel reads."""
    assert tool_call_delta_entry(2, "c1", "focus", '{"a":') == {
        "index": 2,
        "id": "c1",
        "function": {"name": "focus", "arguments": '{"a":'},
    }
    assert tool_call_delta_entry(2, arguments="1}") == {
        "index": 2,
        "id": None,
        "function": {"name": None, "arguments": "1}"},
    }


@pytest.mark.parametrize("index", [True, False, "1", None, 1.5, float("nan")])
def test_tool_call_delta_entry_rejects_unusable_index(index) -> None:
    """Without a real slot index two concurrent calls cannot be kept apart."""
    with pytest.raises(TypeError):
        tool_call_delta_entry(index)


def test_tool_call_delta_entry_rejects_negative_index() -> None:
    """A negative slot cannot address a pending call."""
    with pytest.raises(ValueError):
        tool_call_delta_entry(-1)


@pytest.mark.parametrize("value", [1, True, 0.5, {}, []])
def test_tool_call_delta_entry_rejects_non_text_fields(value) -> None:
    """Provider ids, names and argument text are text or absent."""
    with pytest.raises(TypeError):
        tool_call_delta_entry(0, call_id=value)
    with pytest.raises(TypeError):
        tool_call_delta_entry(0, name=value)
    with pytest.raises(TypeError):
        tool_call_delta_entry(0, arguments=value)
