"""Tests for the PolyAI realtime plugin: defaults, session and tool shaping, reply options."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

import pytest

from livekit.agents import llm, utils
from livekit.plugins.openai.realtime import realtime_model as _openai
from livekit.plugins.polyai import KnowledgeTopic, RealtimeModel
from livekit.plugins.polyai.realtime.realtime_model import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    RealtimeSession,
)

pytestmark = [pytest.mark.unit]

KEY = "poly-test-key"


# --------------------------------------------------------------- RealtimeModel


def test_model_requires_a_key() -> None:
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(ValueError, match="POLY_API_KEY"):
            RealtimeModel()


def test_model_defaults() -> None:
    with patch.dict("os.environ", {"POLY_API_KEY": KEY}, clear=True):
        model = RealtimeModel()
    assert model._opts.api_key == KEY
    assert model._opts.base_url == DEFAULT_BASE_URL
    assert model.model == DEFAULT_MODEL
    assert model.provider == "PolyAI"
    assert model._opts.modalities == ["audio"]
    assert model.capabilities.per_response_tool_choice is False


def test_model_reads_regional_url_from_env() -> None:
    url = "wss://api.us.poly.ai/v1/realtime"
    with patch.dict("os.environ", {"POLY_API_KEY": KEY, "DIALOG_REALTIME_URL": url}, clear=True):
        model = RealtimeModel()
    assert model._opts.base_url == url


def test_interrupt_response_false_is_rejected() -> None:
    from openai.types.realtime.realtime_audio_input_turn_detection import ServerVad

    with pytest.raises(ValueError, match="interrupt_response"):
        RealtimeModel(
            api_key=KEY, turn_detection=ServerVad(type="server_vad", interrupt_response=False)
        )


@pytest.mark.parametrize("target", ["model", "session"])
async def test_interrupt_response_false_is_rejected_on_update(
    real_session_sent: list[Any], target: str
) -> None:
    from openai.types.realtime.realtime_audio_input_turn_detection import ServerVad

    model = RealtimeModel(api_key=KEY)
    session = model.session()
    before = model._opts.turn_detection
    real_session_sent.clear()
    with pytest.raises(ValueError, match="interrupt_response"):
        (model if target == "model" else session).update_options(
            turn_detection=ServerVad(type="server_vad", interrupt_response=False)
        )
    assert real_session_sent == []
    assert model._opts.turn_detection == session._opts.turn_detection == before


# ------------------------------------------------------------- RealtimeSession


def _make_session(model: RealtimeModel) -> RealtimeSession:
    """A session with the plugin's state but no socket."""
    session = RealtimeSession.__new__(RealtimeSession)
    utils.EventEmitter.__init__(session)
    session._realtime_model = model
    session._opts = model._opts
    session._instructions = "You are Ivy."
    session._response_created_futures = {}
    session._tools = llm.ToolContext([])
    session._update_fnc_ctx_lock = asyncio.Lock()
    session._sent: list[Any] = []  # type: ignore[misc]
    return session


@pytest.fixture
def capture_send(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _openai.RealtimeSession, "send_event", lambda self, event: self._sent.append(event)
    )


def test_session_update_carries_poly_fields() -> None:
    model = RealtimeModel(
        api_key=KEY,
        knowledge=[
            KnowledgeTopic(name="Hours", content="9 to 5"),
            {"name": "Returns", "content": "30 days", "actions": "Offer a label."},
        ],
        response_language="es",
        first_message="Hello, this is Ivy.",
    )
    event = _make_session(model)._create_session_update_event()
    body = event["session"]
    assert event["type"] == "session.update"
    assert body["model"] == DEFAULT_MODEL
    assert body["instructions"] == "You are Ivy."
    assert body["poly_knowledge"] == [
        {"name": "Hours", "content": "9 to 5"},
        {"name": "Returns", "content": "30 days", "actions": "Offer a label."},
    ]
    assert body["poly_response_language"] == "es"
    assert body["poly_first_assistant_message"] == "Hello, this is Ivy."


def test_voice_is_left_unset_by_default() -> None:
    body = _make_session(RealtimeModel(api_key=KEY))._create_session_update_event()["session"]
    assert "voice" not in body["audio"]["output"]


def test_voice_is_sent_when_given() -> None:
    model = RealtimeModel(api_key=KEY, voice="cartesia-voice-id")
    body = _make_session(model)._create_session_update_event()["session"]
    assert body["audio"]["output"]["voice"] == "cartesia-voice-id"


def test_tools_carry_poly_speech_and_poly_spoken() -> None:
    @llm.function_tool
    async def look_up_order(order_number: str, hold_line: str) -> str:
        """Look up an order.

        Args:
            order_number: The order number.
            hold_line: What to say while looking.
        """
        return "shipped"

    @llm.function_tool
    async def log_call(note: str) -> None:
        """Log the call.

        Args:
            note: A note.
        """

    model = RealtimeModel(
        api_key=KEY,
        tool_speech={"log_call": "none"},
        spoken_arguments={"look_up_order": "hold_line"},
    )
    event = _make_session(model)._create_tools_update_event([look_up_order, log_call])
    tools = {t["name"]: t for t in event["session"]["tools"]}
    props = tools["look_up_order"]["parameters"]["properties"]
    assert props["hold_line"]["poly_spoken"] is True
    assert "poly_spoken" not in props["order_number"]
    assert tools["log_call"]["poly_speech"] == "none"
    assert "poly_speech" not in tools["look_up_order"]


@pytest.mark.usefixtures("capture_send")
async def test_generate_reply_drops_per_reply_tools() -> None:
    session = _make_session(RealtimeModel(api_key=KEY))
    fut = session.generate_reply(instructions="Be brief.", tool_choice="none")
    fut.cancel()
    (event,) = session._sent
    response = event.response.model_dump(exclude_none=True)
    assert response["instructions"] == "You are Ivy.\nBe brief."
    assert "tool_choice" not in response
    assert "tools" not in response


# ------------------------------------------------------------- review fixes


def test_tool_in_both_speech_options_is_rejected() -> None:
    with pytest.raises(ValueError, match="look_up_order"):
        RealtimeModel(
            api_key=KEY,
            tool_speech={"look_up_order": "required"},
            spoken_arguments={"look_up_order": "hold_line"},
        )


def test_openai_api_version_does_not_switch_to_azure() -> None:
    env = {"POLY_API_KEY": KEY, "OPENAI_API_VERSION": "2025-04-01-preview"}
    with patch.dict("os.environ", env, clear=True):
        model = RealtimeModel()
    assert model._opts.is_azure is False
    assert model._opts.api_version is None
    event = _make_session(model)._create_session_update_event()
    assert event["type"] == "session.update"
    assert event["session"]["type"] == "realtime"


def test_first_message_goes_in_the_first_update_only() -> None:
    session = _make_session(
        RealtimeModel(api_key=KEY, first_message="Hello.", response_language="es")
    )
    first = session._create_session_update_event()["session"]
    again = session._create_session_update_event()["session"]  # as on a reconnect
    assert first["poly_first_assistant_message"] == "Hello."
    assert "poly_first_assistant_message" not in again
    assert again["poly_response_language"] == "es"


def test_session_update_never_carries_a_rejected_tool_choice() -> None:
    session = _make_session(RealtimeModel(api_key=KEY))
    session._opts.tool_choice = "none"
    body = session._create_session_update_event()["session"]
    assert body.get("tool_choice") in (None, "auto")


@pytest.mark.usefixtures("capture_send")
def test_tool_choice_none_hides_tools_until_auto() -> None:
    @llm.function_tool
    async def look_up_order(order_number: str) -> str:
        """Look up an order.

        Args:
            order_number: The order number.
        """
        return "shipped"

    session = _make_session(RealtimeModel(api_key=KEY))
    session._tools = llm.ToolContext([look_up_order])

    session.update_options(tool_choice="none")
    session.update_options(tool_choice="none")  # no second hide
    session.update_options(tool_choice="auto")
    session.update_options(tool_choice="required")  # not accepted: ignored

    sent = [e["session"] for e in session._sent]
    assert [s["tools"] for s in sent][0] == []
    assert [t["name"] for t in sent[1]["tools"]] == ["look_up_order"]
    assert len(sent) == 2
    assert all("tool_choice" not in s for s in sent)


@pytest.mark.usefixtures("capture_send")
async def test_tool_limit_follow_up_restores_tools() -> None:
    """The sequence AgentActivity runs at the tool-call limit with per_response_tool_choice off:
    update_options("none"), generate_reply(), then _restore_rt_tool_choice() with the
    activity's default tool_choice, None."""

    @llm.function_tool
    async def look_up_order(order_number: str) -> str:
        """Look up an order.

        Args:
            order_number: The order number.
        """
        return "shipped"

    session = _make_session(RealtimeModel(api_key=KEY))
    session._tools = llm.ToolContext([look_up_order])

    session.update_options(tool_choice="none")
    session.generate_reply().cancel()
    session.update_options(tool_choice=None)

    tool_updates = [e["session"]["tools"] for e in session._sent if isinstance(e, dict)]
    assert tool_updates[0] == []
    assert [t["name"] for t in tool_updates[-1]] == ["look_up_order"]
    reply = next(e for e in session._sent if not isinstance(e, dict))
    assert "tool_choice" not in reply.response.model_dump(exclude_none=True)


# ---------------------------------------------------- voice and hidden tools, second pass


def _tool(name: str) -> llm.FunctionTool:
    async def tool(order_number: str) -> str:
        """Look up an order.

        Args:
            order_number: The order number.
        """
        return "shipped"

    return llm.function_tool(tool, name=name)


def _tool_names(events: list[Any]) -> list[list[str]]:
    return [
        [t["name"] for t in e["session"]["tools"]]
        for e in events
        if isinstance(e, dict) and "tools" in e.get("session", {})
    ]


@pytest.fixture
def real_session_sent(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Build sessions through the real base __init__, with no socket: every sent event lands here."""
    sent: list[Any] = []

    async def no_socket(self: Any) -> None:
        return None

    monkeypatch.setattr(_openai.RealtimeSession, "_main_task", no_socket)
    monkeypatch.setattr(
        _openai.RealtimeSession, "send_event", lambda self, event: sent.append(event)
    )
    return sent


def _session_updates(sent: list[Any]) -> list[dict[str, Any]]:
    return [
        e["session"]
        for e in sent
        if isinstance(e, dict) and e.get("type") == "session.update" and "tools" not in e["session"]
    ]


async def test_first_update_from_the_real_init_carries_poly_fields(
    real_session_sent: list[Any],
) -> None:
    session = RealtimeModel(api_key=KEY, first_message="Hello, this is Ivy.").session()
    (first,) = _session_updates(real_session_sent)
    assert first["poly_first_assistant_message"] == "Hello, this is Ivy."
    assert "voice" not in first["audio"]["output"]
    assert (
        session._create_session_update_event()["session"].get("poly_first_assistant_message")
        is None
    )


@pytest.mark.usefixtures("capture_send")
def test_voice_set_on_the_session_is_kept_for_reconnects() -> None:
    session = _make_session(RealtimeModel(api_key=KEY))
    session.update_options(voice="cartesia-voice-id")
    # A reconnect sends the full session update again.
    body = session._create_session_update_event()["session"]
    assert body["audio"]["output"]["voice"] == "cartesia-voice-id"


async def test_voice_set_on_the_model_reaches_new_sessions(real_session_sent: list[Any]) -> None:
    model = RealtimeModel(api_key=KEY)
    model.update_options(voice="cartesia-voice-id")
    model.session()
    (first,) = _session_updates(real_session_sent)
    assert first["audio"]["output"]["voice"] == "cartesia-voice-id"


async def test_tool_choice_none_on_the_model_hides_tools_in_new_sessions(
    real_session_sent: list[Any],
) -> None:
    model = RealtimeModel(api_key=KEY)
    model.update_options(tool_choice="none")
    session = model.session()

    await session.update_tools([_tool("look_up_order")])
    assert [t.id for t in session.tools.flatten()] == ["look_up_order"]
    assert _tool_names(real_session_sent) == [[]]

    session.emit("session_reconnected", llm.RealtimeSessionReconnectedEvent())
    assert _tool_names(real_session_sent) == [[], []]

    session.update_options(tool_choice="auto")
    assert _tool_names(real_session_sent) == [[], [], ["look_up_order"]]


async def test_restoring_none_keeps_tools_hidden_when_the_model_says_none(
    real_session_sent: list[Any],
) -> None:
    """AgentActivity overrides the choice for a reply, then restores None: the model's choice."""
    model = RealtimeModel(api_key=KEY)
    model.update_options(tool_choice="none")
    session = model.session()
    await session.update_tools([_tool("look_up_order")])

    session.update_options(tool_choice="auto")
    session.update_options(tool_choice=None)

    assert _tool_names(real_session_sent) == [[], ["look_up_order"], []]


@pytest.mark.usefixtures("capture_send")
async def test_per_reply_tools_stay_hidden_with_tool_choice_none() -> None:
    """AgentActivity's sequence for generate_reply(tools=[...], tool_choice="none") with
    per_response_tool_choice off: update_options("none"), update_tools(reply tools), the reply,
    then update_options(None) and update_tools(the session's tools) to restore."""
    session = _make_session(RealtimeModel(api_key=KEY))
    session._tools = llm.ToolContext([_tool("look_up_order")])

    session.update_options(tool_choice="none")
    await session.update_tools([_tool("look_up_order"), _tool("cancel_order")])
    assert [t.id for t in session.tools.flatten()] == ["look_up_order", "cancel_order"]
    session.update_options(tool_choice=None)
    await session.update_tools([_tool("look_up_order")])

    assert _tool_names(session._sent) == [
        [],
        [],
        ["look_up_order", "cancel_order"],
        ["look_up_order"],
    ]


@pytest.mark.usefixtures("capture_send")
def test_any_other_tool_choice_brings_hidden_tools_back() -> None:
    session = _make_session(RealtimeModel(api_key=KEY))
    session._tools = llm.ToolContext([_tool("look_up_order")])

    session.update_options(tool_choice="none")
    session.update_options(tool_choice="required")

    assert _tool_names(session._sent) == [[], ["look_up_order"]]
    assert all("tool_choice" not in e["session"] for e in session._sent if isinstance(e, dict))


async def test_tools_are_hidden_again_after_a_reconnect(real_session_sent: list[Any]) -> None:
    session = RealtimeModel(api_key=KEY).session()
    session._tools = llm.ToolContext([_tool("look_up_order")])

    session.emit("session_reconnected", llm.RealtimeSessionReconnectedEvent())
    assert _tool_names(real_session_sent) == []  # tools showing: the replay already sent them

    session.update_options(tool_choice="none")
    session.emit("session_reconnected", llm.RealtimeSessionReconnectedEvent())
    assert _tool_names(real_session_sent) == [[], []]
