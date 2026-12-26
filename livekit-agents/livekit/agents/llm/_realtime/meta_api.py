# Copyright 2023 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Muse Realtime Voice wire protocol (internal to the plugin).

The client's first text frame is the handshake, ``{"model", "session", "authorization"}``,
which the server answers with ``session.created``. Every later event, in both directions, is
an envelope::

    {"event_id": "...", "type": "input_audio_buffer.append",
     "message": {"type": "input_audio_buffer.append", "audio": "<base64 PCM16>"}}

Unions carry their variant in a ``type`` key; a variant whose value isn't an object puts it
under ``value`` (``{"type": "text", "value": "sunny"}``). Enums travel by member name and
binary fields as padded base64. There is no ``session.update``: the handshake fixes the
session's settings. Close codes: 1000 normal; 1008 rejected handshake, unauthorized or
maximum session duration; 1011 server failure.

The conversation's history goes in the handshake's ``preseeded_history``. The server takes no
user or assistant text items and no ``conversation.item.delete``, so the plugin sends neither:
``conversation.item.create`` carries only developer instructions and delegation results.
"""

from __future__ import annotations

import base64
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

DEFAULT_URL = "wss://api.meta.ai/v1/voice/realtime"
DEFAULT_MODEL = "muse-realtime-voice-1.0"

# A voice ID from the voice list in Meta's docs, such as "rain". The server checks it, and refuses
# an unknown ID when the session starts.
Voice: TypeAlias = str
ENDPOINTING_DELAYS_MS = (200, 400, 600, 800, 1000)

# PCM16 at 24 kHz in both directions, mono
SAMPLE_RATE = 24000
NUM_CHANNELS = 1

HANDSHAKE_TIMEOUT = 30.0  # the server drops a connection whose handshake takes longer
# The server limits the handshake's text in tokens: 16,384 for the instructions, 4,096 for the
# delegation instructions and 8,192 for all the history's text, and fails a handshake over a
# limit. It limits a conversation item to 1,024 tokens. The plugin checks text against
# estimate_tokens().
MAX_INSTRUCTIONS_TOKENS = 16_384
MAX_DELEGATION_INSTRUCTIONS_TOKENS = 4_096
MAX_HISTORY_TOKENS = 8_192
MAX_ITEM_TOKENS = 1_024
REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")

TurnDetection = Literal["native_vad", "manual_endpointing"]
DelegationType = Literal["CLIENT", "RESPONSES"]

# In CLIENT delegation the voice model's built-in delegate call carries no arguments; the
# plugin surfaces it as a call to the agent's tool of this name.
CLIENT_DELEGATE_TOOL = "delegate"


def estimate_tokens(text: str) -> int:
    """An estimate of the server's token count that errs high.

    A token is about four English characters but can be a single character in other scripts
    (CJK, for one), so ASCII counts three characters to a token and any other character one.
    """
    ascii_chars = sum(1 for c in text if c.isascii())
    return (len(text) - ascii_chars) + -(-ascii_chars // 3)


def truncate_to_tokens(text: str, limit: int) -> str:
    """The longest prefix of ``text`` whose ``estimate_tokens`` is within ``limit``."""
    if estimate_tokens(text) <= limit:
        return text
    # in thirds of a token: an ASCII character costs one, any other three
    thirds = 0
    for i, c in enumerate(text):
        thirds += 1 if c.isascii() else 3
        if thirds > limit * 3:
            return text[:i]
    return text


# ---------------------------------------------------------------------------
# Handshake
# ---------------------------------------------------------------------------

_SCHEMA_TYPES = frozenset({"object", "array", "string", "number", "integer", "boolean"})
_MAX_SCHEMA_DEPTH = 7


def _resolve_ref(schema: dict[str, Any], defs: dict[str, Any], depth: int) -> dict[str, Any] | None:
    """The local definition a ``$ref`` such as ``#/$defs/Address`` names, if any."""
    ref = schema.get("$ref")
    if not isinstance(ref, str) or depth >= _MAX_SCHEMA_DEPTH:
        return None
    for prefix in ("#/$defs/", "#/definitions/"):
        if ref.startswith(prefix) and isinstance(target := defs.get(ref[len(prefix) :]), dict):
            resolved = {**target, **{k: v for k, v in schema.items() if k != "$ref"}}
            if "$ref" in resolved:
                chained = _resolve_ref(resolved, defs, depth + 1)
                if chained is not None:
                    return chained
            return resolved
    return None


_PRIMITIVE_TYPES = (str, int, float, bool)


def _literal_values(schema: dict[str, Any]) -> list[Any] | None:
    enum = schema.get("enum")
    if isinstance(enum, list):
        return enum
    if "const" in schema:
        return [schema["const"]]
    return None


def _required_names(schema: dict[str, Any]) -> set[str]:
    required = schema.get("required")
    return set(required) if isinstance(required, list) else set()


def _same_schema(first: Any, second: Any) -> bool:
    """Compare JSON schemas, treating ``required`` as an unordered set."""
    if isinstance(first, dict) and isinstance(second, dict):
        if first.keys() != second.keys():
            return False
        for key, value in first.items():
            other = second[key]
            if (
                key == "required"
                and isinstance(value, list)
                and isinstance(other, list)
                and all(isinstance(v, str) for v in value)
                and all(isinstance(v, str) for v in other)
            ):
                if set(value) != set(other):
                    return False
            elif not _same_schema(value, other):
                return False
        return True
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(
            _same_schema(a, b) for a, b in zip(first, second, strict=True)
        )
    return bool(first == second)


def _merge_property_schemas(first: Any, second: Any) -> tuple[Any, bool]:
    """Combine one property's schema from two object variants of a union."""
    if not isinstance(first, dict) or not isinstance(second, dict):
        return first, False
    if first == second:
        return first, True
    if first.get("type") != second.get("type"):
        return first, False

    first_values, second_values = _literal_values(first), _literal_values(second)
    if first_values is not None or second_values is not None:
        if first_values is None or second_values is None:
            return first, False
        merged = dict(first)
        merged.pop("const", None)
        values = [v for v in [*first_values, *second_values] if isinstance(v, _PRIMITIVE_TYPES)]
        if values:
            merged["enum"] = list(dict.fromkeys(values))
        else:
            merged.pop("enum", None)
        return merged, True

    if first.get("type") == "object" or "properties" in first or "properties" in second:
        if not _same_schema(first.get("properties"), second.get("properties")) or _required_names(
            first
        ) != _required_names(second):
            return first, False
    return first, True


def _resolve_property_schema(schema: Any, defs: dict[str, Any], depth: int) -> Any:
    if isinstance(schema, dict) and (resolved := _resolve_ref(schema, defs, depth)) is not None:
        return resolved
    return schema


def _select_union_branch(schema: dict[str, Any], option: dict[str, Any]) -> dict[str, Any]:
    """Use one branch when the variants cannot be merged; keep shared object fields."""
    container_properties = schema.get("properties")
    option_type = option.get("type")
    option_types = (
        [t for t in option_type if t != "null"] if isinstance(option_type, list) else [option_type]
    )
    option_is_object = (
        (bool(option_types) and option_types[0] == "object")
        or isinstance(option.get("properties"), dict)
        or isinstance(option.get("const"), dict)
    )
    option_is_constraint = option.get("type") is None and not any(
        key in option for key in ("properties", "enum", "const", "items")
    )
    if option_is_object or (option_is_constraint and isinstance(container_properties, dict)):
        properties = dict(container_properties or {})
        properties.update(option.get("properties") or {})
        required = list(
            dict.fromkeys([*(schema.get("required") or []), *(option.get("required") or [])])
        )
        result: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            result["required"] = [name for name in properties if name in required]
    else:
        result = dict(option)
    if isinstance(schema.get("description"), str):
        result.setdefault("description", schema["description"])
    return result


def _merge_union_objects(
    schema: dict[str, Any],
    options: list[dict[str, Any]],
    defs: dict[str, Any],
    depth: int,
) -> dict[str, Any] | None:
    """Merge object variants into one schema the server accepts.

    Per-variant requirements stay with Pydantic validation; only fields every variant
    requires are promoted to the merged schema.
    """
    has_container_properties = isinstance(schema.get("properties"), dict)
    if not options:
        return None
    for option in options:
        if option.get("type") is not None and option.get("type") != "object":
            return None
        if (
            option.get("type") is None
            and not isinstance(option.get("properties"), dict)
            and not has_container_properties
        ):
            return None

    properties = {
        name: _resolve_property_schema(prop_schema, defs, depth)
        for name, prop_schema in (schema.get("properties") or {}).items()
    }
    required_sets: list[set[str]] = []
    for option in options:
        required = option.get("required")
        required_sets.append(set(required) if isinstance(required, list) else set())
        for name, prop_schema in (option.get("properties") or {}).items():
            prop_schema = _resolve_property_schema(prop_schema, defs, depth)
            if name in properties:
                merged_prop, compatible = _merge_property_schemas(properties[name], prop_schema)
                if not compatible:
                    return None
                properties[name] = merged_prop
            else:
                properties[name] = prop_schema

    merged: dict[str, Any] = {"type": "object"}
    if isinstance(schema.get("description"), str):
        merged["description"] = schema["description"]
    merged["properties"] = properties
    required = set.intersection(*required_sets) if required_sets else set()
    if isinstance(schema.get("required"), list):
        required.update(schema["required"])
    if required:
        merged["required"] = [name for name in properties if name in required]
    return merged


def sanitize_schema(
    schema: dict[str, Any] | None, depth: int = 0, defs: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Reduce a JSON Schema to the subset the server accepts.

    Framework schemas carry keys such as ``title``, ``default``, ``additionalProperties`` and
    ``anyOf``/``oneOf`` (for ``Optional[...]`` and object unions) that would fail the
    handshake. Local ``$ref``s, which pydantic uses for nested models and enums, are inlined
    from the root's ``$defs``.
    """
    schema = dict(schema or {"type": "object"})
    if defs is None:
        defs = {}
        for key in ("definitions", "$defs"):
            if isinstance(schema.get(key), dict):
                defs.update(schema[key])
    if (resolved := _resolve_ref(schema, defs, depth)) is not None:
        schema = resolved
    union_key = (
        "anyOf"
        if isinstance(schema.get("anyOf"), list)
        else "oneOf"
        if isinstance(schema.get("oneOf"), list)
        else None
    )
    if union_key is not None and "type" not in schema:
        options: list[dict[str, Any]] = []
        for option in schema[union_key]:
            if not isinstance(option, dict):
                continue
            resolved_option = _resolve_ref(option, defs, depth)
            resolved = resolved_option if resolved_option is not None else option
            if resolved.get("type") == "null":
                continue
            options.append(resolved)
        merged = _merge_union_objects(schema, options, defs, depth) if options else None
        if merged is None:
            if options:
                merged = _select_union_branch(schema, options[0])
            else:
                merged = {"type": "string"}
                if "description" in schema:
                    merged["description"] = schema["description"]
        schema = merged
    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        schema_type = next((t for t in schema_type if t != "null"), "string")
    if schema_type not in _SCHEMA_TYPES:
        schema_type = "object" if "properties" in schema else "string"
    out: dict[str, Any] = {"type": schema_type}
    if isinstance(schema.get("description"), str):
        out["description"] = schema["description"]
    if depth < _MAX_SCHEMA_DEPTH:
        properties = schema.get("properties")
        if schema_type == "object" and isinstance(properties, dict):
            out["properties"] = {
                k: sanitize_schema(v, depth + 1, defs) for k, v in properties.items()
            }
            if schema.get("required"):
                out["required"] = [r for r in schema["required"] if r in out["properties"]]
        items = schema.get("items")
        if schema_type == "array" and isinstance(items, dict):
            out["items"] = sanitize_schema(items, depth + 1, defs)
    # values keep their JSON type: an integer enum stays a list of integers
    enum = schema["enum"] if isinstance(schema.get("enum"), list) else None
    if enum is None and "const" in schema:
        enum = [schema["const"]]
    if values := [v for v in enum or [] if isinstance(v, (str, int, float, bool))]:
        out["enum"] = values
    return out


@dataclass
class SessionConfig:
    """Everything the handshake fixes for the session."""

    model: str = DEFAULT_MODEL
    instructions: str | None = None  # added to the model's system prompt
    voice: Voice | None = None  # None: the server's default voice
    # the language the voice model replies in, by name ("Spanish"); the handshake has no
    # language field, so it goes out as a line of the instructions
    language: str | None = None
    turn_detection: TurnDetection = "native_vad"
    create_response: bool = True
    endpointing_delay_ms: int | None = None  # native_vad only
    max_output_tokens: int | None = None
    delegation: DelegationType | None = None
    # RESPONSES delegation: the backend's tools and settings
    # flat function definitions, as parse_function_tools("openai.responses") makes them
    tools: list[dict[str, Any]] = field(default_factory=list)
    web_search: bool = False  # the backend may also search the web
    responses_model: str | None = None
    responses_instructions: str | None = None
    reasoning_effort: str | None = None
    # (role, text), role "user", "assistant" or "developer"
    preseeded_history: list[tuple[str, str]] = field(default_factory=list)
    # CLIENT delegation: what the backend can do, one capability per line ("- ..."), or a
    # sentence. It goes out as session.delegation_instructions, which tell the voice model which
    # requests to hand over; the server's own default for CLIENT is general.
    backend_description: str | None = None
    # Sent verbatim as session.delegation_instructions in either delegation mode, instead of
    # the text built from `backend_description` (CLIENT) or by the server from the tools
    # (RESPONSES).
    delegation_instructions: str | None = None

    def validate(self) -> None:
        if self.voice is not None and not self.voice.strip():
            raise ValueError("voice must be non-empty")
        if self.endpointing_delay_ms is not None:
            if self.turn_detection != "native_vad":
                raise ValueError("endpointing_delay_ms applies to native_vad only")
            if self.endpointing_delay_ms not in ENDPOINTING_DELAYS_MS:
                raise ValueError(f"endpointing_delay_ms must be one of {ENDPOINTING_DELAYS_MS}")
        # the limit applies to the whole field, the language line included
        if estimate_tokens(session_instructions(self)) > MAX_INSTRUCTIONS_TOKENS:
            raise ValueError(f"instructions are limited to {MAX_INSTRUCTIONS_TOKENS} tokens")
        for name, text in (
            ("delegation_instructions", self.delegation_instructions),
            ("backend_description", self.backend_description),
        ):
            if text and estimate_tokens(text) > MAX_DELEGATION_INSTRUCTIONS_TOKENS:
                raise ValueError(
                    f"{name} is limited to {MAX_DELEGATION_INSTRUCTIONS_TOKENS} tokens"
                )
        if self.reasoning_effort is not None and self.reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}")


def trim_history(
    history: list[tuple[str, str]], limit: int = MAX_HISTORY_TOKENS
) -> list[tuple[str, str]]:
    """The most recent turns that fit the handshake's history limit."""
    kept: list[tuple[str, str]] = []
    total = 0
    for role, text in reversed(history):
        tokens = estimate_tokens(text)
        if total + tokens > limit:
            break
        kept.append((role, text))
        total += tokens
    return list(reversed(kept))


# The server's documented template for session.delegation_instructions: one line for each
# thing the backend can do.
DELEGATION_INSTRUCTIONS_HEADER = (
    "## Delegated Backend Capabilities\n\nThe backend can use these tools:\n"
)
GENERIC_BACKEND = "Look up information and take actions on the user's behalf."


def _capability_lines(description: str | None) -> list[str]:
    """Template lines: a description already in lines ("- ...") keeps them; any other text is
    the `delegate` tool's line."""
    lines = [line.strip() for line in (description or "").splitlines() if line.strip()]
    if lines and all(line.startswith("- ") for line in lines):
        return lines
    return [f"- `{CLIENT_DELEGATE_TOOL}`: {' '.join(lines) or GENERIC_BACKEND}"]


def delegation_instructions(config: SessionConfig) -> str | None:
    """The session's delegation_instructions, or None to send none.

    The developer's text goes out verbatim. Otherwise CLIENT delegation sends the template
    built from the backend description, which tells the voice model which requests the
    backend can handle (the server's own default is general), and RESPONSES delegation sends
    none: the server writes them from the tools.
    """
    if not config.delegation:
        return None
    if config.delegation_instructions:
        return config.delegation_instructions
    if config.delegation == "CLIENT":
        return DELEGATION_INSTRUCTIONS_HEADER + "\n".join(
            _capability_lines(config.backend_description)
        )
    return None


# A session always carries instructions: the server needs them to reply, and to take a
# preseeded history. This default applies when the agent has none.
DEFAULT_INSTRUCTIONS = (
    "You are a helpful, friendly voice assistant. Keep replies brief and natural."
)


def session_instructions(config: SessionConfig) -> str:
    """The developer's instructions, or the default when there are none, then the language."""
    instructions = config.instructions or DEFAULT_INSTRUCTIONS
    if config.language:
        instructions += (
            f"\n\nSpeak {config.language}: respond only in {config.language}, whatever language"
            " the user speaks."
        )
    return instructions


def responses_tools(config: SessionConfig) -> list[dict[str, Any]]:
    """The RESPONSES delegation backend's tools: the agent's functions, then web search."""
    tools: list[dict[str, Any]] = []
    for fn in config.tools:
        tool: dict[str, Any] = {"type": "function", "name": fn["name"]}
        if fn.get("description"):
            tool["description"] = fn["description"]
        params = sanitize_schema(fn.get("parameters"))
        if params.get("properties") or params.get("type") != "object":
            tool["parameters"] = params
        tools.append(tool)
    if config.web_search:
        tools.append({"type": "web_search"})
    return tools


def build_handshake(config: SessionConfig, access_token: str) -> dict[str, Any]:
    """The handshake frame; ``access_token`` goes in verbatim."""
    config.validate()
    vad: dict[str, Any] = {"type": config.turn_detection}
    if config.turn_detection == "native_vad" and config.endpointing_delay_ms is not None:
        vad["endpointing_delay_ms"] = config.endpointing_delay_ms
    audio_format = {"type": "audio/pcm", "rate": SAMPLE_RATE}
    output: dict[str, Any] = {"format": audio_format}
    if config.voice:
        output["voice"] = config.voice
    session: dict[str, Any] = {
        "audio": {
            "input": {
                "format": audio_format,
                "turn_detection": {"create_response": config.create_response, "vad_settings": vad},
            },
            "output": output,
        }
    }
    session["instructions"] = session_instructions(config)
    if (delegation_text := delegation_instructions(config)) is not None:
        if estimate_tokens(delegation_text) > MAX_DELEGATION_INSTRUCTIONS_TOKENS:
            raise ValueError(
                f"delegation instructions are limited to {MAX_DELEGATION_INSTRUCTIONS_TOKENS} tokens"
            )
        session["delegation_instructions"] = delegation_text
    if config.max_output_tokens is not None:
        session["max_output_tokens"] = config.max_output_tokens
    if config.delegation:
        delegation: dict[str, Any] = {"type": config.delegation}
        if config.delegation == "RESPONSES":
            responses: dict[str, Any] = {}
            if config.responses_model:
                responses["model"] = config.responses_model
            if config.responses_instructions:
                responses["instructions"] = config.responses_instructions
            if tools := responses_tools(config):
                responses["tools"] = tools
            if config.reasoning_effort:
                responses["reasoning"] = {"effort": config.reasoning_effort}
            if responses:
                delegation["responses"] = responses
        session["delegation"] = delegation
    history = trim_history(config.preseeded_history)
    if history:
        session["preseeded_history"] = [{"role": r, "text": t} for r, t in history]
    return {
        "model": config.model,
        "session": session,
        "authorization": {"access_token": access_token},
    }


# ---------------------------------------------------------------------------
# Client events
# ---------------------------------------------------------------------------


def _chunk(event_type: str, **payload: Any) -> dict[str, Any]:
    return {
        "event_id": f"evt_{uuid.uuid4().hex[:16]}",
        "type": event_type,
        "message": {"type": event_type, **payload},
    }


def encode(event: dict[str, Any]) -> str:
    return json.dumps(event, separators=(",", ":"))


def build_audio_append(pcm16: bytes) -> dict[str, Any]:
    return _chunk("input_audio_buffer.append", audio=base64.b64encode(pcm16).decode())


def build_commit() -> dict[str, Any]:
    """manual_endpointing only: the server refuses a commit with native_vad."""
    return _chunk("input_audio_buffer.commit")


def build_response_create() -> dict[str, Any]:
    """No parameters. Refused while a reply is generating or being cancelled."""
    return _chunk("response.create")


def build_response_cancel(response_id: str | None = None) -> dict[str, Any]:
    """With ``response_id``, a cancel that arrives after that response ended is refused
    rather than cancelling the next one."""
    if response_id:
        return _chunk("response.cancel", response_id=response_id)
    return _chunk("response.cancel")


def clamp_item_text(text: str) -> str:
    """The text, cut to fit the server's ``MAX_ITEM_TOKENS`` limit on an item."""
    return truncate_to_tokens(text, MAX_ITEM_TOKENS)


# Before a bare response.create, a developer instruction: the server needs new context since
# the last assistant turn to reply, and a reply into an empty conversation is a greeting.
CONTINUE_INSTRUCTION = "Respond now, continuing the conversation naturally."
# developer instructions persist and the server deletes nothing, so this one supersedes an
# unheard-results note once a reply has told the user
UNHEARD_RESULTS_HEARD_INSTRUCTION = (
    "The user has now heard the results they missed earlier. Don't repeat them unless asked."
)
START_INSTRUCTION = (
    "This is the start of a new conversation, and nothing has been said yet. "
    "Greet the user briefly. Don't refer to anything earlier."
)


def reply_nudge(last_item_role: str | None) -> str | None:
    """The developer instruction to send before a bare response.create, if one is needed."""
    if last_item_role is None:
        return START_INSTRUCTION
    if last_item_role == "assistant":
        return CONTINUE_INSTRUCTION
    return None


def build_developer_instruction(text: str) -> dict[str, Any]:
    """Developer steering: trusted, persists across turns, never read out."""
    return _chunk(
        "conversation.item.create",
        item={
            "type": "instruction",
            "role": "developer",
            "content": [{"type": "input_text", "text": clamp_item_text(text)}],
        },
    )


def build_delegation_output(delegation_id: str, text: str) -> dict[str, Any]:
    """CLIENT delegation's result; follow it with response.create."""
    return _chunk(
        "conversation.item.create",
        item={
            "type": "commentary",
            "role": "delegation_output",
            "delegation_id": delegation_id,
            "content": [{"type": "input_text", "text": clamp_item_text(text)}],
        },
    )


def build_delegation_tool_output(call_id: str, output: str) -> dict[str, Any]:
    """RESPONSES delegation: the answer to one delegation.tool_call."""
    return _chunk(
        "delegation.item.create",
        item={
            "type": "function_call_output",
            "call_id": call_id,
            "output": {"type": "text", "value": output},
        },
    )


def build_delegation_response_create() -> dict[str, Any]:
    """RESPONSES delegation: run the backend's next step once its calls are answered.

    It names no delegation: the server matches the tool outputs to their calls. It steps the
    delegations whose outputs arrived since the last step, and with none re-runs or starts
    one, so this is sent only once a finished step's calls all have outputs.
    """
    return _chunk("delegation.response.create")


# ---------------------------------------------------------------------------
# Server events
# ---------------------------------------------------------------------------


@dataclass
class SessionStarted:
    # the RESPONSES delegation backend's model, as the server reports it (its default when unset)
    responses_model: str | None = None


@dataclass
class SpeechStarted:
    item_id: str | None


@dataclass
class SpeechStopped:
    item_id: str | None


@dataclass
class InputTranscript:
    item_id: str | None
    text: str
    final: bool  # False: `text` is a delta to append; True: the whole transcript


@dataclass
class InputTranscriptFailed:
    item_id: str | None


@dataclass
class ItemAdded:
    """A conversation item the server added (or finished), of either side."""

    role: str | None
    item_id: str | None = None


@dataclass
class ItemDeleted:
    item_id: str | None


@dataclass
class ResponseStarted:
    response_id: str


@dataclass
class AudioDelta:
    response_id: str | None
    audio: bytes


@dataclass
class OutputTranscriptDelta:
    response_id: str | None
    delta: str


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    # the delegation backend's Responses API usage breaks these out; the voice model's doesn't
    cached_tokens: int = 0  # of input_tokens
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0  # of output_tokens


@dataclass
class ResponseDone:
    response_id: str | None
    status: str = "completed"  # completed, cancelled, incomplete or failed
    error: str | None = None
    usage: Usage = field(default_factory=Usage)
    # e.g. turn_detected or client_cancelled for a cancelled response
    reason: str | None = None


@dataclass
class DelegationCreated:
    """CLIENT delegation: do the work, answer with delegation_output and response.create."""

    delegation_id: str


@dataclass
class DelegationToolCall:
    """RESPONSES delegation: run the function, answer with delegation.item.create."""

    delegation_id: str
    call_id: str
    name: str
    arguments: str


@dataclass
class DelegationDone:
    delegation_id: str
    status: str
    error: str | None = None
    # the backend step's Responses API usage, billed apart from the voice model
    usage: Usage | None = None


@dataclass
class SafetyViolation:
    violation_type: str  # PROMPT or RESPONSE


@dataclass
class ErrorEvent:
    type: str
    message: str
    code: str | None = None
    event_id: str | None = None  # the client event it answers
    param: str | None = None  # the handshake field it refuses, e.g. session.audio.output.voice


@dataclass
class UnknownEvent:
    type: str | None


ServerEvent: TypeAlias = (
    SessionStarted
    | SpeechStarted
    | SpeechStopped
    | InputTranscript
    | InputTranscriptFailed
    | ItemAdded
    | ItemDeleted
    | ResponseStarted
    | AudioDelta
    | OutputTranscriptDelta
    | ResponseDone
    | DelegationCreated
    | DelegationToolCall
    | DelegationDone
    | SafetyViolation
    | ErrorEvent
    | UnknownEvent
)


def _opt_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return 0
    return int(value)


def _b64(value: Any) -> bytes:
    try:
        return base64.b64decode(value or "")
    except (ValueError, TypeError):
        return b""


def _usage(value: Any) -> Usage:
    if not isinstance(value, dict):
        return Usage()
    input_details = value.get("input_tokens_details")
    input_details = input_details if isinstance(input_details, dict) else {}
    output_details = value.get("output_tokens_details")
    output_details = output_details if isinstance(output_details, dict) else {}
    return Usage(
        input_tokens=_count(value.get("input_tokens")),
        output_tokens=_count(value.get("output_tokens")),
        total_tokens=_count(value.get("total_tokens")),
        cached_tokens=_count(input_details.get("cached_tokens")),
        cache_write_tokens=_count(input_details.get("cache_write_tokens")),
        reasoning_tokens=_count(output_details.get("reasoning_tokens")),
    )


def _error_message(value: Any) -> str | None:
    return _opt_str(value.get("message")) if isinstance(value, dict) else None


# Documented server events the plugin has no use for: progress markers, and echoes of what it
# sent. Like any other unhandled event, they're ignored, but without a debug line each.
IGNORED_EVENTS = frozenset(
    {
        "input_audio_buffer.committed",
        "response.output_item.added",
        "response.output_item.done",
        "response.content_part.added",
        "response.content_part.done",
        "response.output_audio.done",
        "response.output_audio_transcript.done",
        "delegation.item.created",
    }
)


def parse_server_message(raw: str | bytes) -> ServerEvent:
    """Turn one WebSocket frame into a typed event. Never raises on unexpected input."""
    if not isinstance(raw, str):
        return UnknownEvent(type=None)
    try:
        data = json.loads(raw)
    except ValueError:
        return UnknownEvent(type=None)
    if not isinstance(data, dict):
        return UnknownEvent(type=None)
    m = data.get("message")
    if not isinstance(m, dict):
        m = {}  # some deployments send "message": null
    t = _opt_str(data.get("type")) or _opt_str(m.get("type"))

    if t == "session.created":
        session = m.get("session")
        delegation = session.get("delegation") if isinstance(session, dict) else None
        responses = delegation.get("responses") if isinstance(delegation, dict) else None
        model = responses.get("model") if isinstance(responses, dict) else None
        return SessionStarted(responses_model=_opt_str(model))
    if t == "input_audio_buffer.speech_started":
        return SpeechStarted(item_id=_opt_str(m.get("item_id")))
    if t == "input_audio_buffer.speech_stopped":
        return SpeechStopped(item_id=_opt_str(m.get("item_id")))
    if t == "conversation.item.input_audio_transcription.delta":
        return InputTranscript(_opt_str(m.get("item_id")), _str(m.get("delta")), final=False)
    if t == "conversation.item.input_audio_transcription.completed":
        return InputTranscript(_opt_str(m.get("item_id")), _str(m.get("transcript")), final=True)
    if t == "conversation.item.input_audio_transcription.failed":
        return InputTranscriptFailed(item_id=_opt_str(m.get("item_id")))
    if t in ("conversation.item.added", "conversation.item.done"):
        item = m.get("item")
        item = item if isinstance(item, dict) else {}
        return ItemAdded(role=_opt_str(item.get("role")), item_id=_opt_str(item.get("id")))
    if t == "conversation.item.deleted":
        return ItemDeleted(item_id=_opt_str(m.get("item_id")))
    if t == "response.created":
        response = m.get("response")
        return ResponseStarted(_str(response.get("id")) if isinstance(response, dict) else "")
    if t == "response.output_audio.delta":
        return AudioDelta(_opt_str(m.get("response_id")), _b64(m.get("delta")))
    if t == "response.output_audio_transcript.delta":
        return OutputTranscriptDelta(_opt_str(m.get("response_id")), _str(m.get("delta")))
    if t == "response.done":
        response = m.get("response")
        response = response if isinstance(response, dict) else {}
        details = response.get("status_details")
        details = details if isinstance(details, dict) else {}
        return ResponseDone(
            response_id=_opt_str(response.get("id")),
            status=_opt_str(response.get("status")) or _opt_str(details.get("type")) or "completed",
            error=_error_message(details.get("error")),
            usage=_usage(response.get("usage")),
            reason=_opt_str(details.get("reason")),
        )
    if t == "conversation.delegation.created":
        return DelegationCreated(delegation_id=_str(m.get("delegation_id")))
    if t == "delegation.tool_call":
        args = m.get("arguments", "{}")
        return DelegationToolCall(
            delegation_id=_str(m.get("delegation_id")),
            call_id=_str(m.get("call_id")),
            name=_str(m.get("name")),
            arguments=args if isinstance(args, str) else json.dumps(args),
        )
    if t == "delegation.response.done":
        return DelegationDone(
            delegation_id=_str(m.get("delegation_id")),
            status=_opt_str(m.get("status")) or "completed",
            error=_error_message(m.get("error")),
            usage=_usage(m["usage"]) if isinstance(m.get("usage"), dict) else None,
        )
    if t == "safety_violation":
        return SafetyViolation(violation_type=_str(m.get("violation_type")))
    if t == "error":
        e = m.get("error")
        e = e if isinstance(e, dict) else {}
        return ErrorEvent(
            type=_opt_str(e.get("type")) or "server_error",
            message=_str(e.get("message")),
            code=_opt_str(e.get("code")),
            event_id=_opt_str(e.get("event_id")),
            param=_opt_str(e.get("param")),
        )
    return UnknownEvent(type=t)
