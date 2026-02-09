# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "httpx",
# ]
# ///
from __future__ import annotations

import ast
import json
import operator
import os
import platform
import sys
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Generator, Literal, Union

import httpx

DEFAULT_TIMEOUT = 60.0
CONVERSATION_DIR = Path.home() / ".tinyclient" / "conversations"

# =============================================================================
# Serialization Mixin
# =============================================================================

def _serialize_value(val: Any) -> Any:
    """Recursively serialize a value for JSON storage."""
    if isinstance(val, Enum):
        return val.value
    if hasattr(val, 'to_dict'):
        return val.to_dict()
    if isinstance(val, list):
        return [_serialize_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _serialize_value(v) for k, v in val.items()}
    return val

class SerializableMixin:
    """Mixin providing generic to_dict/from_dict for dataclasses."""

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _serialize_value(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Any:
        """Override in subclasses that need custom deserialization."""
        raise NotImplementedError(f"{cls.__name__} must implement from_dict")

# =============================================================================
# System Prompt & Rules Generation
# =============================================================================

RULES_FILENAME = ".rules"
GLOBAL_RULES_PATH = Path.home() / ".tinyclient" / RULES_FILENAME


def _read_rules_file(path: Path) -> str | None:
    """Read a rules file if it exists and is readable."""
    try:
        if path.is_file():
            return path.read_text().strip()
    except (OSError, PermissionError):
        pass
    return None

def collect_rules_hierarchy(cwd: Path | None = None) -> list[tuple[str, str]]:
    """Collect rules from global → root → cwd, returning (source, content) pairs.
    
    Order:
    1. Global rules (~/.tinyclient/.rules)
    2. Hierarchy from root to parent of cwd
    3. CWD rules (.rules in current directory)
    """
    cwd = (cwd or Path.cwd()).resolve()
    rules: list[tuple[str, str]] = []
    
    # 1. Global rules
    if content := _read_rules_file(GLOBAL_RULES_PATH):
        rules.append(("~/.tinyclient/.rules", content))
    
    # 2. Hierarchy from root to cwd (inclusive)
    # Build path components from root to cwd
    parts = list(cwd.parts)
    hierarchy_paths: list[Path] = []
    
    for i in range(1, len(parts) + 1):
        hierarchy_paths.append(Path(*parts[:i]))
    
    # Skip global path if it's in hierarchy (avoid duplicate)
    global_parent = GLOBAL_RULES_PATH.parent.resolve()
    
    for dir_path in hierarchy_paths:
        rules_path = dir_path / RULES_FILENAME
        # Skip if this is the global rules location
        if rules_path.resolve() == GLOBAL_RULES_PATH.resolve():
            continue
        if content := _read_rules_file(rules_path):
            # Use relative path for display if under home, else absolute
            try:
                display = f"~/{rules_path.relative_to(Path.home())}"
            except ValueError:
                display = str(rules_path)
            rules.append((display, content))
    
    return rules

def generate_system_prompt(custom_instructions: str | None = None, cwd: Path | None = None) -> str:
    """Generate the full system prompt with identity, context, and rules.
    Structure:
    1. Identity & capabilities
    2. System information (date, time, OS, cwd)
    3. Rules hierarchy (global → directory chain → cwd)
    4. Custom instructions (--system flag)
    """
    cwd = (cwd or Path.cwd()).resolve()
    now = datetime.now()
    utc_now = datetime.now(timezone.utc)
    tz_name = now.astimezone().tzname() or "local"
    
    # Try to make cwd display nicer
    try:
        cwd_display = f"~/{cwd.relative_to(Path.home())}"
    except ValueError:
        cwd_display = str(cwd)
    
    sections: list[str] = []
    # 1. Identity
    sections.append("""
    You are Daemon, a state-of-the-art AI agent.
    You are helpful, precise, and efficient. You provide direct answers without unnecessary preamble. When given tasks, you execute them thoroughly and report results concisely.
    """)
    # 2. System Information
    system_info = f"""## System Information
- Date: {now.strftime('%A, %B %d, %Y')}
- Time: {now.strftime('%H:%M')} {tz_name} ({utc_now.strftime('%H:%M')} UTC)
- OS: {platform.system()} {platform.release()} ({platform.machine()})
- Working Directory: {cwd_display}"""
    sections.append(system_info)
    
    # 3. Rules hierarchy
    rules = collect_rules_hierarchy(cwd)
    if rules:
        rules_section = "## Rules\n"
        for source, content in rules:
            rules_section += f"\n### From {source}\n{content}\n"
        sections.append(rules_section.rstrip())
    
    # 4. Custom instructions
    if custom_instructions:
        sections.append(f"## Custom Instructions\n{custom_instructions}")
    
    return "\n\n".join(sections)

# =============================================================================
# Data Models
# =============================================================================

class Role(Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"
    DEVELOPER = "developer"

@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    function: Callable[..., str] | None = None

@dataclass
class ToolCall(SerializableMixin):
    id: str
    name: str
    arguments: dict[str, Any]
    thought_signature: str | None = None
    item_id: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolCall:
        return cls(
            id=data["id"], name=data["name"], arguments=data["arguments"],
            thought_signature=data.get("thought_signature"), item_id=data.get("item_id"),
        )

@dataclass
class ToolResult(SerializableMixin):
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ToolResult:
        return cls(
            tool_call_id=data["tool_call_id"], name=data["name"],
            content=data["content"], is_error=data.get("is_error", False),
        )

@dataclass
class ThinkingBlock(SerializableMixin):
    content: str
    signature: str | None = None
    is_redacted: bool = False
    redacted_data: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThinkingBlock:
        return cls(
            content=data["content"], signature=data.get("signature"),
            is_redacted=data.get("is_redacted", False), redacted_data=data.get("redacted_data"),
        )

@dataclass
class ReasoningSummary(SerializableMixin):
    text: str
    type: str = "summary_text"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReasoningSummary:
        return cls(text=data["text"], type=data.get("type", "summary_text"))

@dataclass
class Message(SerializableMixin):
    role: Role
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    thinking_blocks: list[ThinkingBlock] = field(default_factory=list)
    reasoning_summaries: list[ReasoningSummary] = field(default_factory=list)
    name: str | None = None
    raw_content_blocks: list[dict] | None = None
    openai_output_items: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        return cls(
            role=Role(data["role"]),
            content=data["content"],
            tool_calls=[ToolCall.from_dict(tc) for tc in data.get("tool_calls", [])],
            tool_results=[ToolResult.from_dict(tr) for tr in data.get("tool_results", [])],
            thinking_blocks=[ThinkingBlock.from_dict(tb) for tb in data.get("thinking_blocks", [])],
            reasoning_summaries=[ReasoningSummary.from_dict(rs) for rs in data.get("reasoning_summaries", [])],
            name=data.get("name"),
            raw_content_blocks=data.get("raw_content_blocks"),
            openai_output_items=data.get("openai_output_items", []),
        )

    def sanitize_for_provider_switch(self) -> Message:
        """Strip provider-specific artifacts, keeping semantic content."""
        return Message(
            role=self.role,
            content=self.content,
            tool_calls=[ToolCall(id=tc.id, name=tc.name, arguments=tc.arguments) for tc in self.tool_calls],
            tool_results=list(self.tool_results),
            thinking_blocks=[ThinkingBlock(content=tb.content, is_redacted=tb.is_redacted) for tb in self.thinking_blocks],
            reasoning_summaries=list(self.reasoning_summaries),
            name=self.name,
        )

@dataclass
class TokenUsage(SerializableMixin):
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    cache_creation_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def _apply(self, other: TokenUsage, op: Callable[[int, int], int]) -> None:
        """Apply binary operation to all fields in-place."""
        self.input_tokens = op(self.input_tokens, other.input_tokens)
        self.output_tokens = op(self.output_tokens, other.output_tokens)
        self.reasoning_tokens = op(self.reasoning_tokens, other.reasoning_tokens)
        self.cached_tokens = op(self.cached_tokens, other.cached_tokens)
        self.cache_creation_tokens = op(self.cache_creation_tokens, other.cache_creation_tokens)

    def __add__(self, other: TokenUsage) -> TokenUsage:
        result = TokenUsage(self.input_tokens, self.output_tokens, self.reasoning_tokens, self.cached_tokens, self.cache_creation_tokens)
        result._apply(other, operator.add)
        return result

    def __iadd__(self, other: TokenUsage) -> TokenUsage:
        self._apply(other, operator.add)
        return self

    def merge(self, other: TokenUsage) -> None:
        """Merge another TokenUsage, taking max of each field (for partial streaming updates)."""
        self._apply(other, max)

    @classmethod
    def from_dict(cls, data: dict[str, int]) -> TokenUsage:
        return cls(
            input_tokens=data.get("input_tokens", 0),
            output_tokens=data.get("output_tokens", 0),
            reasoning_tokens=data.get("reasoning_tokens", 0),
            cached_tokens=data.get("cached_tokens", 0),
            cache_creation_tokens=data.get("cache_creation_tokens", 0),
        )

@dataclass
class StreamChunk:
    content: str = ""
    thinking: str = ""
    thinking_signature: str | None = None
    is_redacted_thinking: bool = False
    redacted_data: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    reasoning_summary: str = ""
    openai_output_items: list[dict] = field(default_factory=list)
    is_complete: bool = False
    usage: TokenUsage | None = None
    stop_reason: str | None = None
    raw_event: dict | None = None
    content_block: dict | None = None

@dataclass
class Response:
    content: str
    thinking_blocks: list[ThinkingBlock]
    tool_calls: list[ToolCall]
    usage: TokenUsage
    stop_reason: str
    model: str
    provider: str
    raw_content_blocks: list[dict] | None = None
    reasoning_summaries: list[ReasoningSummary] = field(default_factory=list)

# =============================================================================
# Conversation Store
# =============================================================================

@dataclass
class ConversationTurn(SerializableMixin):
    message: Message
    timestamp: str
    source_provider: str
    source_model: str
    usage: TokenUsage = field(default_factory=TokenUsage)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConversationTurn:
        return cls(
            message=Message.from_dict(data["message"]),
            timestamp=data["timestamp"],
            source_provider=data["source_provider"],
            source_model=data["source_model"],
            usage=TokenUsage.from_dict(data.get("usage", {})),
        )

@dataclass
class ConversationStore:
    """Provider-agnostic conversation storage with persistence."""
    turns: list[ConversationTurn] = field(default_factory=list)
    system_prompt: str | None = None
    custom_instructions: str | None = None  # User's original instructions (for regeneration)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    _last_provider: str | None = field(default=None, repr=False)

    @property
    def messages(self) -> list[Message]:
        return [t.message for t in self.turns]

    @property
    def total_usage(self) -> TokenUsage:
        total = TokenUsage()
        for turn in self.turns:
            total += turn.usage
        return total

    def ensure_system_prompt(self, custom_instructions: str | None = None) -> str:
        """Ensure system prompt exists, generating one if needed.
        
        Called on first turn to generate system prompt with dynamic context.
        Custom instructions are baked into the prompt and preserved.
        Returns the system prompt.
        """
        if self.system_prompt is None:
            # Store custom instructions for potential regeneration
            self.custom_instructions = custom_instructions
            self.system_prompt = generate_system_prompt(custom_instructions)
        return self.system_prompt

    def add_turn(self, message: Message, provider: str, model: str, usage: TokenUsage | None = None) -> None:
        self.turns.append(ConversationTurn(
            message=message,
            timestamp=datetime.now(timezone.utc).isoformat(),
            source_provider=provider,
            source_model=model,
            usage=usage or TokenUsage(),
        ))
        self._last_provider = provider

    def clear(self) -> None:
        self.turns = []
        self._last_provider = None
        self.system_prompt = None  # Reset so next turn gets fresh timestamp

    def sanitize_for_provider(self, new_provider: str) -> None:
        if self._last_provider and self._last_provider != new_provider:
            self.turns = [
                ConversationTurn(
                    message=t.message.sanitize_for_provider_switch(),
                    timestamp=t.timestamp,
                    source_provider=t.source_provider,
                    source_model=t.source_model,
                    usage=t.usage,
                )
                for t in self.turns
            ]
        self._last_provider = new_provider

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "1.0",
            "created_at": self.created_at,
            "name": self.name,
            "system_prompt": self.system_prompt,
            "custom_instructions": self.custom_instructions,
            "metadata": self.metadata,
            "turns": [t.to_dict() for t in self.turns],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConversationStore:
        store = cls(
            created_at=data.get("created_at", datetime.now(timezone.utc).isoformat()),
            name=data.get("name"),
            system_prompt=data.get("system_prompt"),
            custom_instructions=data.get("custom_instructions"),
            metadata=data.get("metadata", {}),
            turns=[ConversationTurn.from_dict(t) for t in data.get("turns", [])],
        )
        if store.turns:
            store._last_provider = store.turns[-1].source_provider
        return store

    def save(self, name: str | None = None) -> Path:
        CONVERSATION_DIR.mkdir(parents=True, exist_ok=True)
        save_name = name or self.name or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.name = save_name
        path = CONVERSATION_DIR / f"{save_name}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, name: str) -> ConversationStore:
        path = CONVERSATION_DIR / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Conversation '{name}' not found")
        return cls.from_dict(json.loads(path.read_text()))

    @classmethod
    def list_saved(cls) -> list[tuple[str, str, int]]:
        if not CONVERSATION_DIR.exists():
            return []
        results = []
        for path in CONVERSATION_DIR.glob("*.json"):
            try:
                data = json.loads(path.read_text())
                results.append((path.stem, data.get("created_at", "unknown"), len(data.get("turns", []))))
            except (json.JSONDecodeError, OSError):
                continue
        return sorted(results, key=lambda x: x[1], reverse=True)

# =============================================================================
# Provider Configuration
# =============================================================================

@dataclass
class OpenAIConfig:
    reasoning_effort: Literal["low", "medium", "high"] = "medium"
    reasoning_summary: Literal["auto", "concise", "detailed"] | None = "auto"
    use_developer_role: bool = True

@dataclass
class AnthropicConfig:
    thinking_budget: int = 10000
    interleaved_thinking: bool = False
    enable_caching: bool = True
    cache_ttl: Literal["5m", "1h"] = "5m"

@dataclass
class GeminiConfig:
    thinking_level: Literal["low", "medium", "high", "minimal"] = "high"
    media_resolution: Literal["low", "medium", "high", "ultra_high"] | None = None

    def validate_thinking_level(self, model: str) -> None:
        is_flash = "flash" in model.lower()
        if not is_flash and self.thinking_level in {"minimal", "medium"}:
            raise ValueError(
                f"thinking_level '{self.thinking_level}' is only supported by Gemini Flash models. "
                f"Gemini Pro only supports 'low' or 'high'."
            )

# =============================================================================
# Shared Utilities
# =============================================================================

def iter_sse_events(response: httpx.Response) -> Generator[dict, None, None]:
    for line in response.iter_lines():
        if line.startswith("data: ") and (data := line[6:]) != "[DONE]":
            try:
                yield json.loads(data)
            except json.JSONDecodeError:
                continue

@dataclass
class ToolCallAccumulator:
    pending: dict[str, dict] = field(default_factory=dict)

    def start(self, key: str, id: str, name: str, **extra: Any) -> None:
        self.pending[key] = {"id": id, "name": name, "arguments": "", **extra}

    def append_args(self, key: str, delta: str) -> None:
        if key in self.pending:
            self.pending[key]["arguments"] += delta

    def finalize(self, key: str) -> ToolCall | None:
        if (data := self.pending.pop(key, None)) is None:
            return None
        try:
            args = json.loads(data["arguments"]) if data["arguments"] else {}
        except json.JSONDecodeError:
            args = {}
        return ToolCall(
            id=data["id"], name=data["name"], arguments=args,
            thought_signature=data.get("thought_signature"), item_id=data.get("item_id"),
        )

class GeminiSignatureChain:
    """Tracks Gemini thought signatures across multi-turn conversations."""

    def __init__(self):
        self.signatures: list[tuple[str, str | None]] = []

    def add(self, tool_call_id: str, signature: str | None) -> None:
        self.signatures.append((tool_call_id, signature))

    def validate_parallel_calls(self, tool_calls: list[ToolCall]) -> None:
        """Validate that only the first parallel call has a signature."""
        if len(tool_calls) <= 1:
            return
        has_sig = [tc.thought_signature is not None for tc in tool_calls]
        # First call should have signature; subsequent calls should not
        if not has_sig[0] and any(has_sig[1:]):
            raise ValueError("Invalid signature chain: non-first parallel function call has signature")

    def get_chain(self) -> list[str]:
        return [sig for _, sig in self.signatures if sig is not None]

# =============================================================================
# Safe Calculator
# =============================================================================

SAFE_OPS: dict[type, Callable] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}

def _safe_eval_node(node: ast.AST) -> Union[int, float]:
    match node:
        case ast.Constant(value=v) if isinstance(v, (int, float)):
            return v
        case ast.BinOp(left=left, op=op, right=right) if type(op) in SAFE_OPS:
            return SAFE_OPS[type(op)](_safe_eval_node(left), _safe_eval_node(right))
        case ast.UnaryOp(op=op, operand=operand) if type(op) in SAFE_OPS:
            return SAFE_OPS[type(op)](_safe_eval_node(operand))
        case ast.Expression(body=body):
            return _safe_eval_node(body)
        case _:
            raise ValueError(f"Unsupported: {type(node).__name__}")

def safe_calculate(expression: str) -> str:
    try:
        result = _safe_eval_node(ast.parse(expression, mode="eval"))
        # Use modulo check for float-safe integer detection
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return str(result)
    except SyntaxError as e:
        return f"Syntax error: {e}"
    except ZeroDivisionError:
        return "Error: Division by zero"
    except Exception as e:
        return f"Error: {e}"

def create_calculator_tool() -> ToolDefinition:
    return ToolDefinition(
        name="calculator",
        description="Evaluate a mathematical expression. Supports: +, -, *, /, %, ** (power), parentheses.",
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "The mathematical expression to evaluate"}},
            "required": ["expression"],
        },
        function=lambda expression: safe_calculate(expression),
    )

# =============================================================================
# Provider Base Class
# =============================================================================

class Provider(ABC):
    name: str = "base"

    def __init__(self, api_key: str | None = None, model: str | None = None, timeout: float = DEFAULT_TIMEOUT):
        self.api_key = api_key
        self.model = model or self.default_model
        self.timeout = timeout
        self.tools: dict[str, ToolDefinition] = {}
        self.custom_instructions: str | None = None  # User-provided instructions (--system flag)
        self._client: httpx.Client | None = None

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout)
        return self._client

    def close(self) -> None:
        if self._client:
            self._client.close()
            self._client = None

    def __enter__(self) -> Provider:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @property
    @abstractmethod
    def default_model(self) -> str: ...

    @property
    @abstractmethod
    def base_url(self) -> str: ...

    @property
    @abstractmethod
    def headers(self) -> dict[str, str]: ...

    @abstractmethod
    def _build_payload(self, messages: list[Message], system_prompt: str | None) -> dict[str, Any]: ...

    @abstractmethod
    def _handle_event(self, event: dict, chunk: StreamChunk, accumulator: ToolCallAccumulator, state: dict) -> None: ...

    def _format_tools(self) -> list[dict] | None:
        return None

    def _request_params(self) -> dict | None:
        return None

    def stream(self, messages: list[Message], system_prompt: str | None = None) -> Generator[StreamChunk, None, None]:
        payload = self._build_payload(messages, system_prompt)
        request = self.client.build_request(
            "POST", self.base_url, json=payload, headers=self.headers, params=self._request_params(),
        )
        response = self.client.send(request, stream=True)

        if response.status_code >= 400:
            error_body = response.read().decode()
            try:
                error_msg = json.dumps(json.loads(error_body), indent=2)
            except json.JSONDecodeError:
                error_msg = error_body[:1000]
            response.close()
            raise httpx.HTTPStatusError(f"HTTP {response.status_code}: {error_msg}", request=request, response=response)

        accumulator = ToolCallAccumulator()
        state: dict[str, Any] = {}

        try:
            for event in iter_sse_events(response):
                chunk = StreamChunk(raw_event=event)
                self._handle_event(event, chunk, accumulator, state)
                yield chunk
        finally:
            response.close()

    def register_tool(self, tool: ToolDefinition) -> None:
        self.tools[tool.name] = tool

    def execute_tool(self, tool_call: ToolCall) -> ToolResult:
        tool = self.tools.get(tool_call.name)
        if not tool or not tool.function:
            return ToolResult(tool_call.id, tool_call.name, f"Error: Tool '{tool_call.name}' not found", is_error=True)
        try:
            return ToolResult(tool_call.id, tool_call.name, str(tool.function(**tool_call.arguments)))
        except Exception as e:
            return ToolResult(tool_call.id, tool_call.name, f"Error: {e}", is_error=True)

    def chat(self, user_input: str, store: ConversationStore) -> Generator[StreamChunk, None, Response]:
        # Ensure system prompt exists (generated on first turn with dynamic context)
        # Uses provider's custom_instructions if store doesn't have a prompt yet
        store.ensure_system_prompt(self.custom_instructions)
        
        store.add_turn(Message(role=Role.USER, content=user_input), provider=self.name, model=self.model)

        while True:
            content = ""
            thinking_blocks: list[ThinkingBlock] = []
            reasoning_summaries: list[ReasoningSummary] = []
            openai_output_items: list[dict] = []
            current_thinking = ""
            current_signature: str | None = None
            current_redacted_data: str | None = None
            is_redacted = False
            tool_calls: list[ToolCall] = []
            usage = TokenUsage()
            stop_reason = ""
            raw_content_blocks: list[dict] = []
            current_reasoning_summary = ""

            for chunk in self.stream(store.messages, system_prompt=store.system_prompt):
                content += chunk.content

                if chunk.thinking:
                    current_thinking += chunk.thinking
                if chunk.thinking_signature:
                    current_signature = chunk.thinking_signature
                if chunk.is_redacted_thinking:
                    is_redacted = True
                if chunk.redacted_data:
                    current_redacted_data = chunk.redacted_data
                if chunk.reasoning_summary:
                    current_reasoning_summary += chunk.reasoning_summary
                if chunk.openai_output_items:
                    openai_output_items = chunk.openai_output_items

                if chunk.content_block:
                    block_type = chunk.content_block.get("type")
                    if block_type == "thinking" and current_thinking:
                        thinking_blocks.append(ThinkingBlock(current_thinking, current_signature, False))
                        current_thinking = ""
                        current_signature = None
                    elif block_type == "redacted_thinking":
                        thinking_blocks.append(ThinkingBlock("", None, True, chunk.content_block.get("data")))
                    if chunk.content_block.get("type") != "text" or chunk.content_block.get("text"):
                        raw_content_blocks.append(chunk.content_block)

                tool_calls.extend(chunk.tool_calls)
                if chunk.usage:
                    usage.merge(chunk.usage)
                stop_reason = chunk.stop_reason or stop_reason
                yield chunk

            if current_thinking:
                thinking_blocks.append(ThinkingBlock(current_thinking, current_signature, is_redacted, current_redacted_data))
            if current_reasoning_summary:
                reasoning_summaries.append(ReasoningSummary(text=current_reasoning_summary))

            assistant_msg = Message(
                role=Role.ASSISTANT, content=content, thinking_blocks=thinking_blocks,
                reasoning_summaries=reasoning_summaries, tool_calls=tool_calls,
                raw_content_blocks=raw_content_blocks if raw_content_blocks else None,
                openai_output_items=openai_output_items,
            )
            store.add_turn(assistant_msg, provider=self.name, model=self.model, usage=usage)

            if not tool_calls:
                return Response(
                    content=content, thinking_blocks=thinking_blocks, tool_calls=tool_calls,
                    usage=usage, stop_reason=stop_reason, model=self.model, provider=self.name,
                    raw_content_blocks=raw_content_blocks if raw_content_blocks else None,
                    reasoning_summaries=reasoning_summaries,
                )

            results = []
            for tc in tool_calls:
                result = self.execute_tool(tc)
                results.append(result)
                yield StreamChunk(tool_results=[result])

            store.add_turn(Message(role=Role.TOOL, content="", tool_results=results), provider=self.name, model=self.model)

# =============================================================================
# OpenAI Provider (Responses API)
# =============================================================================

class OpenAIProvider(Provider):
    name = "openai"
    REASONING_MODELS = frozenset({"o1", "o3", "o3-mini", "o4", "o4-mini", "gpt-5", "gpt-5-mini", "gpt-5-nano"})

    def __init__(
        self, api_key: str | None = None, model: str | None = None,
        timeout: float = DEFAULT_TIMEOUT, config: OpenAIConfig | None = None,
    ):
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set")
        super().__init__(api_key, model, timeout)
        self.config = config or OpenAIConfig()

    def _is_reasoning_model(self) -> bool:
        return any(rm in self.model.lower() for rm in self.REASONING_MODELS)

    @property
    def default_model(self) -> str:
        return "gpt-5-mini"

    @property
    def base_url(self) -> str:
        return "https://api.openai.com/v1/responses"

    @property
    def headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}

    def _format_messages(self, messages: list[Message]) -> list[dict]:
        formatted = []
        for msg in messages:
            match msg.role:
                case Role.USER:
                    formatted.append({"role": "user", "content": msg.content})
                case Role.DEVELOPER:
                    formatted.append({"role": "developer", "content": msg.content})
                case Role.ASSISTANT:
                    if msg.openai_output_items:
                        formatted.extend(msg.openai_output_items)
                    else:
                        # Reasoning summaries as separate items (best effort)
                        for rs in msg.reasoning_summaries:
                            formatted.append({
                                "type": "reasoning", 
                                "summary": [{"type": "summary_text", "text": rs.text}]
                            })
                        # Message content
                        content = [{"type": "output_text", "text": msg.content}] if msg.content else []
                        formatted.append({"type": "message", "role": "assistant", "content": content})
                        # Tool calls
                        for tc in msg.tool_calls:
                            item_id = tc.item_id or f"fc_{uuid.uuid4().hex[:24]}"
                            formatted.append({
                                "type": "function_call", "id": item_id, "call_id": tc.id,
                                "name": tc.name, "arguments": json.dumps(tc.arguments),
                            })
                case Role.TOOL:
                    for r in msg.tool_results:
                        formatted.append({"type": "function_call_output", "call_id": r.tool_call_id, "output": r.content})
        return formatted

    def _format_tools(self) -> list[dict] | None:
        if not self.tools:
            return None
        return [{"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters}
                for t in self.tools.values()]

    def _build_payload(self, messages: list[Message], system_prompt: str | None) -> dict[str, Any]:
        formatted_messages = self._format_messages(messages)

        # For reasoning models, use developer role for system prompt
        if system_prompt and self._is_reasoning_model() and self.config.use_developer_role:
            formatted_messages.insert(0, {"role": "developer", "content": system_prompt})

        payload: dict[str, Any] = {"model": self.model, "stream": True, "input": formatted_messages}

        # For non-reasoning models (or when not using developer role), use instructions parameter
        if system_prompt and not (self._is_reasoning_model() and self.config.use_developer_role):
            payload["instructions"] = system_prompt

        if tools := self._format_tools():
            payload["tools"] = tools

        if self._is_reasoning_model():
            reasoning_config: dict[str, Any] = {"effort": self.config.reasoning_effort}
            if self.config.reasoning_summary:
                reasoning_config["summary"] = self.config.reasoning_summary
            payload["reasoning"] = reasoning_config
            if self.tools:
                payload["include"] = ["reasoning.encrypted_content"]

        return payload

    def _handle_event(self, event: dict, chunk: StreamChunk, acc: ToolCallAccumulator, state: dict) -> None:
        match event.get("type"):
            case "response.output_text.delta":
                chunk.content = event.get("delta", "")
            case "response.reasoning_summary_text.delta":
                chunk.reasoning_summary = event.get("delta", "")
            case "response.output_item.added":
                item = event.get("item", {})
                if item.get("type") == "function_call":
                    acc.start(str(event.get("output_index", 0)), item.get("call_id", ""),
                              item.get("name", ""), item_id=item.get("id", ""))
            case "response.function_call_arguments.delta":
                acc.append_args(str(event.get("output_index", 0)), event.get("delta", ""))
            case "response.function_call_arguments.done":
                if tc := acc.finalize(str(event.get("output_index", 0))):
                    chunk.tool_calls.append(tc)
            case "response.completed":
                resp = event.get("response", {})
                usage = resp.get("usage", {})
                chunk.usage = TokenUsage(
                    input_tokens=usage.get("input_tokens", 0),
                    output_tokens=usage.get("output_tokens", 0),
                    reasoning_tokens=usage.get("output_tokens_details", {}).get("reasoning_tokens", 0),
                    cached_tokens=usage.get("input_tokens_details", {}).get("cached_tokens", 0),
                )
                chunk.stop_reason = resp.get("stop_reason", "end_turn")
                chunk.is_complete = True
                chunk.openai_output_items = resp.get("output", [])

# =============================================================================
# Anthropic Provider
# =============================================================================

class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(
        self, api_key: str | None = None, model: str | None = None,
        timeout: float = DEFAULT_TIMEOUT, config: AnthropicConfig | None = None,
        interleaved_thinking: bool = False,
    ):
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")
        super().__init__(api_key, model, timeout)
        self.config = config if config else AnthropicConfig(interleaved_thinking=interleaved_thinking)

    @property
    def default_model(self) -> str:
        return "claude-sonnet-4-5-20250929"

    @property
    def base_url(self) -> str:
        return "https://api.anthropic.com/v1/messages"

    @property
    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        if self.config.interleaved_thinking:
            headers["anthropic-beta"] = "interleaved-thinking-2025-05-14"
        return headers

    def _cache_control(self) -> dict:
        """Generate cache_control block with configured TTL."""
        cc = {"type": "ephemeral"}
        if self.config.cache_ttl == "1h":
            cc["ttl"] = "1h"
        return cc

    def _format_messages(self, messages: list[Message]) -> list[dict]:
        formatted = []
        last_idx = len(messages) - 1
        cache = self.config.enable_caching

        for i, msg in enumerate(messages):
            is_last = (i == last_idx)

            match msg.role:
                case Role.USER:
                    if cache and is_last:
                        formatted.append({
                            "role": "user",
                            "content": [{"type": "text", "text": msg.content, "cache_control": self._cache_control()}]
                        })
                    else:
                        formatted.append({"role": "user", "content": msg.content})
                case Role.ASSISTANT:
                    if msg.raw_content_blocks:
                        filtered = [b for b in msg.raw_content_blocks if not (b.get("type") == "text" and not b.get("text"))]
                        if filtered:
                            formatted.append({"role": "assistant", "content": filtered})
                    else:
                        content = []
                        for tb in msg.thinking_blocks:
                            if tb.is_redacted:
                                content.append({"type": "redacted_thinking", "data": tb.redacted_data})
                            else:
                                block: dict[str, Any] = {"type": "thinking", "thinking": tb.content}
                                if tb.signature:
                                    block["signature"] = tb.signature
                                content.append(block)
                        if msg.content:
                            content.append({"type": "text", "text": msg.content})
                        for tc in msg.tool_calls:
                            content.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments})
                        if content:
                            formatted.append({"role": "assistant", "content": content})
                case Role.TOOL:
                    content = [{"type": "tool_result", "tool_use_id": r.tool_call_id, "content": r.content, "is_error": r.is_error}
                               for r in msg.tool_results]
                    if content:
                        if cache and is_last:
                            content[-1]["cache_control"] = self._cache_control()
                        formatted.append({"role": "user", "content": content})
        return formatted

    def _format_tools(self) -> list[dict] | None:
        if not self.tools:
            return None
        tools = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in self.tools.values()]
        if self.config.enable_caching and tools:
            tools[-1]["cache_control"] = self._cache_control()
        return tools

    def _build_payload(self, messages: list[Message], system_prompt: str | None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model, "max_tokens": 16384, "stream": True,
            "messages": self._format_messages(messages),
            "thinking": {"type": "enabled", "budget_tokens": self.config.thinking_budget},
        }
        if system_prompt:
            if self.config.enable_caching:
                payload["system"] = [{
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": self._cache_control()
                }]
            else:
                payload["system"] = system_prompt
        if tools := self._format_tools():
            payload["tools"] = tools
        return payload

    def _handle_event(self, event: dict, chunk: StreamChunk, acc: ToolCallAccumulator, state: dict) -> None:
        match event.get("type"):
            case "content_block_start":
                block = event.get("content_block", {})
                block_type = block.get("type")
                block_id = block.get("id")
                state.update({"block_type": block_type, "block_id": block_id, "current_block": dict(block),
                              "thinking_text": "", "thinking_signature": "", "text_content": ""})
                if block_type == "thinking" and "signature" in block:
                    state["thinking_signature"] = block["signature"]
                    chunk.thinking_signature = block["signature"]
                elif block_type == "redacted_thinking":
                    chunk.is_redacted_thinking = True
                    chunk.redacted_data = block.get("data")
                elif block_type == "tool_use":
                    acc.start(block_id, block_id, block.get("name", ""))

            case "content_block_delta":
                delta = event.get("delta", {})
                match delta.get("type"):
                    case "text_delta":
                        text = delta.get("text", "")
                        chunk.content = text
                        state["text_content"] = state.get("text_content", "") + text
                    case "thinking_delta":
                        thinking = delta.get("thinking", "")
                        chunk.thinking = thinking
                        state["thinking_text"] = state.get("thinking_text", "") + thinking
                    case "signature_delta":
                        sig = delta.get("signature", "")
                        chunk.thinking_signature = sig
                        state["thinking_signature"] = state.get("thinking_signature", "") + sig
                    case "input_json_delta":
                        if bid := state.get("block_id"):
                            acc.append_args(bid, delta.get("partial_json", ""))

            case "content_block_stop":
                block_type = state.get("block_type")
                current_block = state.get("current_block", {})
                if stop_sig := event.get("content_block", {}).get("signature"):
                    state["thinking_signature"] = stop_sig

                if block_type == "thinking":
                    current_block["thinking"] = state.get("thinking_text", "")
                    if sig := state.get("thinking_signature"):
                        current_block["signature"] = sig
                    chunk.content_block = current_block
                elif block_type == "redacted_thinking":
                    chunk.content_block = current_block
                elif block_type == "tool_use":
                    if bid := state.get("block_id"):
                        if tc := acc.finalize(bid):
                            chunk.tool_calls.append(tc)
                            current_block["input"] = tc.arguments
                    chunk.content_block = current_block
                elif block_type == "text" and (text := state.get("text_content")):
                    current_block["text"] = text
                    chunk.content_block = current_block

                state.update({"block_type": None, "block_id": None, "current_block": None,
                              "text_content": "", "thinking_text": "", "thinking_signature": ""})

            case "message_delta":
                chunk.stop_reason = event.get("delta", {}).get("stop_reason", "")
                if usage := event.get("usage"):
                    chunk.usage = TokenUsage(output_tokens=usage.get("output_tokens", 0))

            case "message_start":
                if usage := event.get("message", {}).get("usage"):
                    chunk.usage = TokenUsage(
                        input_tokens=usage.get("input_tokens", 0),
                        cached_tokens=usage.get("cache_read_input_tokens", 0),
                        cache_creation_tokens=usage.get("cache_creation_input_tokens", 0),
                    )

            case "message_stop":
                chunk.is_complete = True

# =============================================================================
# Gemini Provider
# =============================================================================

class GeminiProvider(Provider):
    name = "gemini"

    def __init__(
        self, api_key: str | None = None, model: str | None = None,
        timeout: float = DEFAULT_TIMEOUT, config: GeminiConfig | None = None,
        thinking_level: Literal["low", "medium", "high", "minimal"] = "high",
    ):
        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set")
        super().__init__(api_key, model, timeout)
        self.config = config if config else GeminiConfig(thinking_level=thinking_level)
        self.config.validate_thinking_level(self.model)
        self._signature_chain = GeminiSignatureChain()

    @property
    def default_model(self) -> str:
        return "gemini-3-flash-preview"

    @property
    def base_url(self) -> str:
        return f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:streamGenerateContent"

    @property
    def headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "x-goog-api-key": self.api_key}

    def _request_params(self) -> dict:
        return {"alt": "sse"}

    def _format_messages(self, messages: list[Message]) -> list[dict]:
        formatted = []
        for msg in messages:
            match msg.role:
                case Role.USER:
                    formatted.append({"role": "user", "parts": [{"text": msg.content}]})
                case Role.ASSISTANT:
                    parts = []
                    if msg.content:
                        parts.append({"text": msg.content})
                    for tc in msg.tool_calls:
                        part: dict[str, Any] = {"functionCall": {"name": tc.name, "args": tc.arguments}}
                        if tc.thought_signature:
                            part["thoughtSignature"] = tc.thought_signature
                        parts.append(part)
                    if parts:
                        formatted.append({"role": "model", "parts": parts})
                case Role.TOOL:
                    parts = [{"functionResponse": {"name": r.name, "response": {"result": r.content}}} for r in msg.tool_results]
                    if parts:
                        formatted.append({"role": "user", "parts": parts})
        return formatted

    def _format_tools(self) -> list[dict] | None:
        if not self.tools:
            return None
        return [{"functionDeclarations": [
            {"name": t.name, "description": t.description, "parameters": t.parameters} for t in self.tools.values()
        ]}]

    def _build_payload(self, messages: list[Message], system_prompt: str | None) -> dict[str, Any]:
        generation_config: dict[str, Any] = {
            "thinkingConfig": {"thinkingLevel": self.config.thinking_level, "includeThoughts": True},
            "temperature": 1.0,
        }
        if self.config.media_resolution:
            resolution_map = {"low": "media_resolution_low", "medium": "media_resolution_medium",
                             "high": "media_resolution_high", "ultra_high": "media_resolution_ultra_high"}
            generation_config["mediaResolution"] = resolution_map[self.config.media_resolution]

        payload: dict[str, Any] = {"contents": self._format_messages(messages), "generationConfig": generation_config}
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if tools := self._format_tools():
            payload["tools"] = tools
        return payload

    def _handle_event(self, event: dict, chunk: StreamChunk, acc: ToolCallAccumulator, state: dict) -> None:
        if candidates := event.get("candidates"):
            candidate = candidates[0]
            parallel_calls: list[ToolCall] = []

            for part in candidate.get("content", {}).get("parts", []):
                if part.get("thought"):
                    chunk.thinking = part.get("text", "")
                elif "text" in part:
                    chunk.content = part["text"]

                if fc := part.get("functionCall"):
                    tc = ToolCall(
                        id=f"call_{uuid.uuid4().hex[:12]}", name=fc["name"],
                        arguments=fc.get("args", {}), thought_signature=part.get("thoughtSignature"),
                    )
                    parallel_calls.append(tc)
                    self._signature_chain.add(tc.id, tc.thought_signature)

            if len(parallel_calls) > 1:
                self._signature_chain.validate_parallel_calls(parallel_calls)
            chunk.tool_calls.extend(parallel_calls)

            if finish := candidate.get("finishReason"):
                chunk.stop_reason = finish
                chunk.is_complete = True

        if usage := event.get("usageMetadata"):
            chunk.usage = TokenUsage(
                input_tokens=usage.get("promptTokenCount", 0),
                output_tokens=usage.get("candidatesTokenCount", 0),
                reasoning_tokens=usage.get("thoughtsTokenCount", 0),
            )

# =============================================================================
# Configuration
# =============================================================================

@dataclass
class Config:
    default_provider: str = "anthropic"
    default_models: dict[str, str] = field(default_factory=lambda: {
        "openai": "gpt-5-mini", "anthropic": "claude-haiku-4-5", "gemini": "gemini-3-flash-preview",
    })

    @staticmethod
    def _try_load(p: Path) -> dict | None:
        try:
            return json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            return None

    @classmethod
    def load(cls, path: str | None = None) -> Config:
        paths = [Path(path)] if path else [Path("tinyclient.json"), Path.home() / ".tinyclient.json"]
        for p in paths:
            if p.exists() and (data := cls._try_load(p)):
                return cls(
                    default_provider=data.get("default_provider", "anthropic"),
                    default_models=data.get("default_models", cls().default_models),
                )
        return cls()

    def save(self, path: str = "tinyclient.json") -> None:
        Path(path).write_text(json.dumps({"default_provider": self.default_provider, "default_models": self.default_models}, indent=2))

    def get_default_model(self, provider: str) -> str:
        return self.default_models.get(provider, "")

# =============================================================================
# Provider Factory
# =============================================================================

ProviderType = Literal["openai", "anthropic", "gemini"]
PROVIDERS: dict[str, type[Provider]] = {"openai": OpenAIProvider, "anthropic": AnthropicProvider, "gemini": GeminiProvider}

def create_provider(
    provider_type: ProviderType, api_key: str | None = None, model: str | None = None,
    config: Config | None = None, timeout: float = DEFAULT_TIMEOUT, **kwargs: Any,
) -> Provider:
    if provider_type not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider_type}")
    model = model or (config.get_default_model(provider_type) if config else None)
    return PROVIDERS[provider_type](api_key=api_key, model=model or None, timeout=timeout, **kwargs)

# =============================================================================
# REPL Output State Machine
# =============================================================================

class OutputMode:
    """Manages mutually exclusive streaming output modes."""
    MODES = {
        "thinking": ("dim", "magenta", "[", "]"),
        "reasoning": ("dim", "cyan", "[Reasoning Summary: ", "]"),
        "content": ("bold", "blue", "\nAssistant: ", ""),
    }

    def __init__(self, color_fn: Callable[[str, str, str], str]):
        self._mode: str | None = None
        self._color = color_fn

    def close_current(self) -> str:
        """Close current mode and return closing string."""
        if not self._mode:
            return ""
        _, color, _, closer = self.MODES[self._mode]
        self._mode = None
        return self._color(closer, "dim", color) + "\n" if closer else "\n"

    def open(self, mode: str, prefix: str = "") -> str:
        """Open a mode, closing previous if different. Returns opener string."""
        output = ""
        if self._mode and self._mode != mode:
            output = self.close_current()
        if self._mode != mode:
            style, color, opener, _ = self.MODES[mode]
            self._mode = mode
            output += self._color(f"\n{prefix}{opener}", style, color)
        return output

    def write(self, mode: str, text: str, prefix: str = "") -> str:
        """Write text in given mode, handling transitions."""
        output = self.open(mode, prefix)
        style, color, _, _ = self.MODES[mode]
        return output + self._color(text, "dim" if mode != "content" else "", color if mode != "content" else "")

# =============================================================================
# REPL Interface
# =============================================================================

class REPL:
    COLORS = {
        "reset": "\033[0m", "bold": "\033[1m", "dim": "\033[2m",
        "red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m",
        "blue": "\033[34m", "magenta": "\033[35m", "cyan": "\033[36m",
    }

    def __init__(self, provider: Provider, config: Config | None = None, use_tools: bool = True):
        self.provider = provider
        self.config = config or Config()
        self.use_tools = use_tools
        self.store = ConversationStore()
        self.show_thinking = True
        self.show_raw_events = False
        self.show_reasoning_summary = True

        self._commands: dict[str, Callable[[str], bool]] = {
            "quit": lambda _: False, "exit": lambda _: False,
            "provider": self._cmd_provider, "model": self._cmd_model,
            "clear": self._cmd_clear, "thinking": self._cmd_thinking,
            "raw": self._cmd_raw, "tokens": self._cmd_tokens,
            "config": self._cmd_config, "help": self._cmd_help,
            "summary": self._cmd_summary, "save": self._cmd_save,
            "load": self._cmd_load, "list": self._cmd_list, "history": self._cmd_history,
            "system": self._cmd_system, "rules": self._cmd_rules,
        }

    def color(self, text: str, *colors: str) -> str:
        if not sys.stdout.isatty():
            return text
        return "".join(self.COLORS.get(c, "") for c in colors) + text + self.COLORS["reset"]

    def print_header(self) -> None:
        print(self.color("=" * 60, "cyan"))
        print(self.color(f"  Daemon | {self.provider.name} / {self.provider.model}", "bold", "cyan"))
        print(self.color("=" * 60, "cyan"))
        cmds = ["/provider", "/model", "/clear", "/thinking", "/summary", "/tokens",
                "/raw", "/config", "/save", "/load", "/list", "/history", "/system", "/rules", "/help", "/quit"]
        print(self.color(f"Commands: {', '.join(cmds)}", "dim"))
        print()

    def _cmd_provider(self, arg: str) -> bool:
        if not arg:
            print(self.color(f"Current: {self.provider.name}. Available: {', '.join(PROVIDERS)}", "cyan"))
            return True
        if arg not in PROVIDERS:
            print(self.color(f"Unknown provider. Available: {', '.join(PROVIDERS)}", "red"))
            return True
        try:
            new = create_provider(arg, model=self.config.get_default_model(arg), timeout=self.provider.timeout)
            # Copy custom instructions (for new conversations)
            new.custom_instructions = self.provider.custom_instructions
            for tool in self.provider.tools.values():
                new.register_tool(tool)
            old_provider = self.provider.name
            self.store.sanitize_for_provider(arg)
            self.provider.close()
            self.provider = new
            msg = f"Switched to {arg} ({self.provider.model})"
            if self.store.turns:
                msg += f". Conversation preserved (sanitized from {old_provider})."
            print(self.color(msg, "green"))
        except ValueError as e:
            print(self.color(f"Error: {e}", "red"))
        return True

    def _cmd_model(self, arg: str) -> bool:
        if arg:
            self.provider.model = arg
            self.config.default_models[self.provider.name] = arg
            print(self.color(f"Model: {arg}", "green"))
        else:
            print(self.color(f"Current: {self.provider.model}", "cyan"))
        return True

    def _cmd_clear(self, _: str) -> bool:
        self.store.clear()
        print(self.color("Conversation cleared.", "green"))
        return True

    def _cmd_thinking(self, _: str) -> bool:
        self.show_thinking = not self.show_thinking
        print(self.color(f"Thinking display: {'on' if self.show_thinking else 'off'}", "green"))
        return True

    def _cmd_summary(self, _: str) -> bool:
        self.show_reasoning_summary = not self.show_reasoning_summary
        print(self.color(f"Reasoning summary: {'on' if self.show_reasoning_summary else 'off'}", "green"))
        return True

    def _cmd_raw(self, _: str) -> bool:
        self.show_raw_events = not self.show_raw_events
        print(self.color(f"Raw events: {'on' if self.show_raw_events else 'off'}", "green"))
        return True

    def _cmd_tokens(self, _: str) -> bool:
        u = self.store.total_usage
        parts = [f"In: {u.input_tokens:,}", f"Out: {u.output_tokens:,}"]
        if u.reasoning_tokens:
            parts.append(f"Reason: {u.reasoning_tokens:,}")
        if u.cached_tokens or u.cache_creation_tokens:
            parts.append(f"Cache[R/W]: {u.cached_tokens:,}/{u.cache_creation_tokens:,}")
        parts.append(f"Total: {u.total_tokens:,}")
        print(self.color(f"Tokens - {' '.join(parts)}", "cyan"))
        return True

    def _cmd_config(self, arg: str) -> bool:
        if arg == "save":
            self.config.save()
            print(self.color("Saved to tinyclient.json", "green"))
        else:
            print(self.color(f"Provider: {self.config.default_provider}", "cyan"))
            for p, m in self.config.default_models.items():
                print(f"  {p}: {m}" + (" (active)" if p == self.provider.name else ""))
        return True

    def _cmd_save(self, arg: str) -> bool:
        if not self.store.turns:
            print(self.color("No conversation to save.", "yellow"))
            return True
        try:
            path = self.store.save(arg if arg else None)
            print(self.color(f"Saved to {path}", "green"))
        except OSError as e:
            print(self.color(f"Error saving: {e}", "red"))
        return True

    def _cmd_load(self, arg: str) -> bool:
        if not arg:
            print(self.color("Usage: /load <name>", "yellow"))
            return True
        try:
            self.store = ConversationStore.load(arg)
            self.store.sanitize_for_provider(self.provider.name)
            print(self.color(f"Loaded '{arg}' ({len(self.store.turns)} turns)", "green"))
        except FileNotFoundError:
            print(self.color(f"Conversation '{arg}' not found. Use /list to see available.", "red"))
        except (json.JSONDecodeError, OSError) as e:
            print(self.color(f"Error loading: {e}", "red"))
        return True

    def _cmd_list(self, _: str) -> bool:
        saved = ConversationStore.list_saved()
        if not saved:
            print(self.color("No saved conversations.", "yellow"))
            return True
        print(self.color("Saved conversations:", "cyan"))
        for name, created, turns in saved:
            print(f"  {name} - {turns} turns ({created[:19]})")
        return True

    def _cmd_history(self, _: str) -> bool:
        if not self.store.turns:
            print(self.color("No conversation history.", "yellow"))
            return True
        print(self.color(f"Conversation history ({len(self.store.turns)} turns):", "cyan"))
        for i, turn in enumerate(self.store.turns):
            role = turn.message.role.value
            info = f"[{turn.source_provider}/{turn.source_model}]"
            preview = (turn.message.content[:60] + "...") if len(turn.message.content) > 60 else turn.message.content
            preview = preview.replace("\n", " ")
            if turn.message.tool_calls:
                preview += f" [+{len(turn.message.tool_calls)} tools]"
            if turn.message.tool_results:
                preview += f" [+{len(turn.message.tool_results)} results]"
            print(f"  {i+1}. {role:9} {self.color(info, 'dim')} {preview}")
        return True

    def _cmd_system(self, arg: str) -> bool:
        """View or set system prompt."""
        if arg:
            # Set new custom instructions (will regenerate system prompt on next clear/new conversation)
            self.provider.custom_instructions = arg
            # If conversation hasn't started, update store's system prompt
            if not self.store.turns:
                self.store.system_prompt = None  # Force regeneration
                self.store.custom_instructions = arg
            print(self.color(f"Custom instructions set. Will apply to {'next' if self.store.turns else 'this'} conversation.", "green"))
        else:
            # Show current system prompt
            if self.store.system_prompt:
                print(self.color("Current system prompt:", "cyan"))
                print(self.store.system_prompt)
            elif self.provider.custom_instructions:
                print(self.color("Custom instructions (system prompt not yet generated):", "cyan"))
                print(self.provider.custom_instructions)
            else:
                print(self.color("No system prompt set. Default context will be generated on first message.", "yellow"))
        return True

    def _cmd_rules(self, _: str) -> bool:
        """Show rules hierarchy that will be/is loaded."""
        rules = collect_rules_hierarchy()
        if not rules:
            print(self.color("No .rules files found.", "yellow"))
            print(self.color(f"  Global: {GLOBAL_RULES_PATH}", "dim"))
            print(self.color(f"  CWD:    {Path.cwd() / RULES_FILENAME}", "dim"))
            return True
        
        print(self.color("Rules hierarchy (loaded in order):", "cyan"))
        for source, content in rules:
            preview = content[:80].replace('\n', ' ')
            if len(content) > 80:
                preview += "..."
            print(f"  {self.color(source, 'green')}")
            print(f"    {self.color(preview, 'dim')}")
        return True

    def _cmd_help(self, _: str) -> bool:
        self.print_header()
        return True

    def handle_command(self, command: str) -> bool:
        parts = command[1:].split(maxsplit=1)
        cmd, arg = parts[0].lower(), parts[1] if len(parts) > 1 else ""
        if handler := self._commands.get(cmd):
            return handler(arg)
        print(self.color(f"Unknown: {cmd}", "red"))
        return True

    def run(self) -> None:
        self.print_header()
        try:
            while True:
                try:
                    inp = input(self.color("\nYou: ", "bold", "green")).strip()
                except (KeyboardInterrupt, EOFError):
                    break
                if not inp:
                    continue
                if inp.startswith("/"):
                    if not self.handle_command(inp):
                        break
                    continue
                self._process_chat(inp)
        finally:
            print(self.color("\nGoodbye!", "cyan"))
            self.provider.close()

    def _process_chat(self, user_input: str) -> None:
        output = OutputMode(self.color)

        try:
            for chunk in self.provider.chat(user_input, self.store):
                # Reasoning summary (OpenAI)
                if chunk.reasoning_summary and self.show_reasoning_summary:
                    print(output.write("reasoning", chunk.reasoning_summary), end="", flush=True)

                # Thinking
                if chunk.thinking and self.show_thinking:
                    prefix = "[Redacted] " if chunk.is_redacted_thinking else ""
                    print(output.write("thinking", chunk.thinking, prefix), end="", flush=True)

                # Tool calls
                if chunk.tool_calls:
                    print(output.close_current(), end="")
                    for tc in chunk.tool_calls:
                        sig = f" sig={tc.thought_signature[:20]}..." if tc.thought_signature else ""
                        print(self.color(f"\n[Tool: {tc.name}({tc.arguments}){sig}]", "yellow"))

                # Tool results
                if chunk.tool_results:
                    print(output.close_current(), end="")
                    for tr in chunk.tool_results:
                        print(self.color(f"\n[Result: {tr.content}]", "yellow"))

                # Content
                if chunk.content:
                    print(output.write("content", chunk.content), end="", flush=True)

                if self.show_raw_events and chunk.raw_event:
                    print(self.color(f"\n[RAW: {json.dumps(chunk.raw_event, indent=2)}]", "dim"))

            print(output.close_current())

        except httpx.HTTPStatusError as e:
            print(self.color(f"\nAPI Error: {e}", "red"))
        except httpx.TimeoutException:
            print(self.color(f"\nTimeout after {self.provider.timeout}s", "red"))
        except Exception as e:
            print(self.color(f"\nError: {e}", "red"))
            import traceback
            traceback.print_exc()

# =============================================================================
# Main
# =============================================================================

def main() -> None:
    import argparse

    config = Config.load()
    parser = argparse.ArgumentParser(description="Daemon - State-of-the-art AI Agent")
    parser.add_argument("--provider", "-p", choices=list(PROVIDERS), default=None)
    parser.add_argument("--model", "-m", help="Model override")
    parser.add_argument("--system", "-s", help="Custom instructions (added to auto-generated system prompt)")
    parser.add_argument("--timeout", "-t", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--no-tools", action="store_true")
    parser.add_argument("--load", "-l", help="Load saved conversation")

    # Anthropic
    parser.add_argument("--interleaved", action="store_true", help="Interleaved thinking (Anthropic)")
    parser.add_argument("--thinking-budget", type=int, default=10000, help="Thinking budget (Anthropic)")
    parser.add_argument("--no-cache", action="store_true", help="Disable prompt caching (Anthropic)")
    parser.add_argument("--cache-ttl", choices=["5m", "1h"], default="5m", help="Cache TTL (Anthropic)")

    # OpenAI
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--reasoning-summary", choices=["auto", "concise", "detailed"])

    # Gemini
    parser.add_argument("--thinking-level", choices=["low", "medium", "high", "minimal"], default="high")
    parser.add_argument("--media-resolution", choices=["low", "medium", "high", "ultra_high"])

    args = parser.parse_args()
    provider_type = args.provider or config.default_provider

    try:
        match provider_type:
            case "anthropic":
                provider = AnthropicProvider(
                    model=args.model or config.get_default_model(provider_type),
                    timeout=args.timeout,
                    config=AnthropicConfig(
                        interleaved_thinking=args.interleaved,
                        thinking_budget=args.thinking_budget,
                        enable_caching=not args.no_cache,
                        cache_ttl=args.cache_ttl,
                    ),
                )
            case "openai":
                provider = OpenAIProvider(
                    model=args.model or config.get_default_model(provider_type),
                    timeout=args.timeout,
                    config=OpenAIConfig(reasoning_effort=args.reasoning_effort, reasoning_summary=args.reasoning_summary),
                )
            case "gemini":
                provider = GeminiProvider(
                    model=args.model or config.get_default_model(provider_type),
                    timeout=args.timeout,
                    config=GeminiConfig(thinking_level=args.thinking_level, media_resolution=args.media_resolution),
                )
            case _:
                provider = create_provider(provider_type, model=args.model, config=config, timeout=args.timeout)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Store custom instructions (will be baked into system prompt on first turn)
    if args.system:
        provider.custom_instructions = args.system
        
    if not args.no_tools:
        provider.register_tool(create_calculator_tool())

    repl = REPL(provider, config=config, use_tools=not args.no_tools)

    if args.load:
        try:
            repl.store = ConversationStore.load(args.load)
            repl.store.sanitize_for_provider(provider.name)
            print(f"Loaded conversation '{args.load}' ({len(repl.store.turns)} turns)")
        except FileNotFoundError:
            print(f"Warning: Conversation '{args.load}' not found, starting fresh")

    repl.run()

if __name__ == "__main__":
    main()
