"""Duplex models whose audio and video go from the room to the model, not through the agent."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import aiohttp
import jwt
import pytest

from livekit import rtc
from livekit.agents import Agent, AgentSession, inference, llm
from livekit.agents.inference.realtime import gpt_live as inference_gpt_live
from livekit.agents.llm import FunctionToolCall
from livekit.agents.llm._realtime import gpt_live as gpt_live_model
from livekit.agents.types import ATTRIBUTE_PUBLISH_ON_BEHALF
from livekit.agents.voice.room_io import AudioInputOptions, RoomIO, RoomOptions
from livekit.agents.voice.room_io._media import RoomMedia, RoomMediaState

from .fake_llm import FakeLLM, FakeLLMResponse
from .test_duplex_adapter import _FakeDuplexModel, _read, _settle
from .test_inference_gemini_live_duplex import _FakeHTTPSession, _start

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

_SECRET = "secret-with-at-least-32-bytes-for-jwt"
_MIC = rtc.TrackSource.SOURCE_MICROPHONE
_CAMERA = rtc.TrackSource.SOURCE_CAMERA
_SCREEN = rtc.TrackSource.SOURCE_SCREENSHARE


class _Publication:
    def __init__(self, sid: str, source: Any, *, muted: bool = False) -> None:
        self.sid, self.source, self.muted, self.subscribed = sid, source, muted, True

    def set_subscribed(self, subscribed: bool) -> None:
        self.subscribed = subscribed


def _participant(identity: str, *pubs: _Publication, on_behalf_of: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        identity=identity,
        attributes={ATTRIBUTE_PUBLISH_ON_BEHALF: on_behalf_of} if on_behalf_of else {},
        track_publications={p.sid: p for p in pubs},
    )


class _Room:
    name = "room-1"

    def __init__(self, *participants: SimpleNamespace) -> None:
        self.handlers: dict[str, list[Callable[..., None]]] = defaultdict(list)
        self.remote_participants = {p.identity: p for p in participants}
        self.local_participant = SimpleNamespace(identity="agent-1")

    def isconnected(self) -> bool:
        return True

    def on(self, event: str, handler: Callable[..., None]) -> None:
        self.handlers[event].append(handler)

    def off(self, event: str, handler: Callable[..., None]) -> None:
        self.handlers[event].remove(handler)

    def fire(self, event: str) -> None:
        for handler in list(self.handlers[event]):
            handler()


def _media(room: _Room, caller: str | None = "caller", **kwargs: Any) -> RoomMedia:
    media = RoomMedia(
        room,  # type: ignore[arg-type]
        caller=lambda: room.remote_participants.get(caller) if caller else None,  # type: ignore[arg-type,return-value]
        wait_for_caller=AsyncMock(),
        **kwargs,
    )
    media.refresh()
    return media


# which tracks the model gets


def test_the_microphone_is_picked() -> None:
    media = _media(_Room(_participant("caller", _Publication("TR_mic", _MIC))))
    assert media.state == RoomMediaState(audio="TR_mic")


def test_a_muted_microphone_keeps_its_place() -> None:
    media = _media(_Room(_participant("caller", _Publication("TR_mic", _MIC, muted=True))))
    assert media.state.audio == "TR_mic"


def test_the_camera_stays_out_unless_video_is_on() -> None:
    room = _Room(_participant("caller", _Publication("TR_cam", _CAMERA)))
    assert _media(room).state.video == ""


def test_the_camera_is_picked_with_video_on() -> None:
    room = _Room(_participant("caller", _Publication("TR_cam", _CAMERA)))
    assert _media(room, takes_video=True).state.video == "TR_cam"


def test_a_muted_camera_is_not_picked() -> None:
    room = _Room(_participant("caller", _Publication("TR_cam", _CAMERA, muted=True)))
    assert _media(room, takes_video=True).state.video == ""


def test_a_shared_screen_wins_over_the_camera() -> None:
    room = _Room(
        _participant("caller", _Publication("TR_cam", _CAMERA), _Publication("TR_scr", _SCREEN))
    )
    assert _media(room, takes_video=True).state.video == "TR_scr"


def test_without_a_caller_there_is_nothing_to_pick() -> None:
    room = _Room(_participant("someone", _Publication("TR_mic", _MIC)))
    assert _media(room, caller=None).state == RoomMediaState()


def test_disabling_audio_takes_the_microphone_away() -> None:
    media = _media(_Room(_participant("caller", _Publication("TR_mic", _MIC))))
    media.set_audio_enabled(False)
    assert media.state.audio == ""


def test_disabling_video_takes_the_camera_away() -> None:
    room = _Room(_participant("caller", _Publication("TR_cam", _CAMERA)))
    media = _media(room, takes_video=True)
    media.set_video_enabled(False)
    assert media.state.video == ""


def test_video_the_room_never_offered_cannot_be_switched_on() -> None:
    room = _Room(_participant("caller", _Publication("TR_cam", _CAMERA)))
    media = _media(room, takes_video=False, video_enabled=False)
    media.set_video_enabled(True)
    assert media.state.video == ""


def test_video_can_be_switched_back_on() -> None:
    room = _Room(_participant("caller", _Publication("TR_cam", _CAMERA)))
    media = _media(room, takes_video=True, video_enabled=False)
    media.set_video_enabled(True)
    assert media.state.video == "TR_cam"


def test_muting_the_model_is_announced_and_keeps_its_tracks() -> None:
    media = _media(_Room(_participant("caller", _Publication("TR_mic", _MIC))))
    seen: list[RoomMediaState] = []
    media.on("changed", seen.append)
    media.set_output_enabled(False)
    assert seen == [RoomMediaState(audio="TR_mic", output_enabled=False)]


def test_a_muted_model_stays_muted_without_a_caller() -> None:
    assert not _media(_Room(), caller=None, output_enabled=False).state.output_enabled


def test_only_a_real_change_is_announced() -> None:
    camera = _Publication("TR_cam", _CAMERA)
    room = _Room(_participant("caller", camera))
    media = _media(room, takes_video=True)
    seen: list[RoomMediaState] = []
    media.on("changed", seen.append)
    room.fire("track_published")
    camera.muted = True
    room.fire("track_muted")
    assert seen == [RoomMediaState()]


def test_a_closed_picker_ignores_the_room() -> None:
    room = _Room(_participant("caller"))
    media = _media(room)
    media.close()
    assert not any(room.handlers.values())


# what the agent still downloads


def test_the_callers_media_is_not_downloaded() -> None:
    mic, camera = _Publication("TR_mic", _MIC), _Publication("TR_cam", _CAMERA)
    _media(_Room(_participant("caller", mic, camera)))
    assert not mic.subscribed
    assert not camera.subscribed


def test_the_models_own_voice_is_not_downloaded() -> None:
    voice = _Publication("TR_voice", _MIC)
    _media(_Room(_participant("agent-1-model", voice, on_behalf_of="agent-1")))
    assert not voice.subscribed


def test_other_participants_are_left_alone() -> None:
    mic = _Publication("TR_other", _MIC)
    _media(_Room(_participant("caller"), _participant("other", mic)))
    assert mic.subscribed


# when the room can supply the media


def _model(*, room_media: bool = True, **kwargs: Any) -> inference.DuplexModel:
    return inference.DuplexModel(
        "openai/gpt-live-1.2",
        api_key="lk-key",
        api_secret=_SECRET,
        room_media=room_media,
        **kwargs,
    )


def _gemini(*, room_media: bool = True, **kwargs: Any) -> inference.GeminiLiveDuplexModel:
    return inference.GeminiLiveDuplexModel(
        "google/gemini-live-duplex-1",
        api_key="lk-key",
        api_secret=_SECRET,
        room_media=room_media,
        **kwargs,
    )


def test_gemini_can_use_the_room_too(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_URL", "wss://acme.livekit.cloud")
    assert _gemini()._supports_room_media()


def test_gemini_does_not_unless_asked_to(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_URL", "wss://acme.livekit.cloud")
    assert not _gemini(room_media=False)._supports_room_media()


def test_cloud_rooms_are_in_reach(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_URL", "wss://acme.livekit.cloud")
    assert _model()._supports_room_media()


def test_self_hosted_rooms_are_not(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_URL", "wss://livekit.example.com")
    assert not _model()._supports_room_media()


def test_a_lookalike_host_is_not(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_URL", "wss://livekit.cloud.example.com")
    assert not _model()._supports_room_media()


def test_room_media_is_off_unless_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVEKIT_URL", "wss://acme.livekit.cloud")
    model = inference.DuplexModel("openai/gpt-live-1.2", api_key="lk-key", api_secret=_SECRET)
    assert not model._supports_room_media()


async def _session(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> tuple[AgentSession, Agent]:
    monkeypatch.setenv("LIVEKIT_URL", "wss://acme.livekit.cloud")
    return AgentSession(llm=_model(**kwargs)), Agent(instructions="")


async def test_an_ordinary_call_uses_the_room(monkeypatch: pytest.MonkeyPatch) -> None:
    session, agent = await _session(monkeypatch)
    assert session._can_use_room_media(agent, RoomOptions())


async def test_noise_cancellation_keeps_audio_in_the_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    session, agent = await _session(monkeypatch)
    options = RoomOptions(
        audio_input=AudioInputOptions(
            noise_cancellation=rtc.NoiseCancellationOptions(module_id="nc", options={})
        )
    )
    assert not session._can_use_room_media(agent, options)


async def test_a_text_only_session_keeps_audio_out_of_the_room(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, agent = await _session(monkeypatch)
    assert not session._can_use_room_media(agent, RoomOptions(audio_input=False))


async def test_custom_audio_output_keeps_audio_in_the_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, agent = await _session(monkeypatch)
    monkeypatch.setattr(session._output, "_audio_sink", SimpleNamespace())
    assert not session._can_use_room_media(agent, RoomOptions())


async def test_custom_video_input_keeps_media_in_the_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, agent = await _session(monkeypatch)
    monkeypatch.setattr(session._input, "_video_stream", SimpleNamespace())
    assert not session._can_use_room_media(agent, RoomOptions())


# the session's own switches and handoffs


def _room_io(session: AgentSession, options: RoomOptions) -> RoomIO:
    room_io = RoomIO(agent_session=session, room=_Room(), options=options)  # type: ignore[arg-type]
    room_io._use_room_media()
    session._room_io = room_io
    return room_io


async def test_the_sessions_output_switch_mutes_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = await _session(monkeypatch)
    media = _room_io(session, RoomOptions()).media
    assert media is not None
    session.output.set_audio_enabled(False)
    assert not media.state.output_enabled
    session.output.set_audio_enabled(True)
    assert media.state.output_enabled


async def test_output_muted_before_the_start_stays_muted(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = await _session(monkeypatch)
    session.output.set_audio_enabled(False)
    media = _room_io(session, RoomOptions()).media
    assert media is not None
    assert not media.state.output_enabled


async def test_the_switches_do_not_warn_about_media_in_the_room(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    session, _ = await _session(monkeypatch)
    _room_io(session, RoomOptions(video_input=True))
    session.output.set_audio_enabled(True)
    session.input.set_audio_enabled(True)
    session.input.set_video_enabled(True)
    assert "cannot enable" not in caplog.text


async def test_switching_on_video_the_room_never_offered_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    session, _ = await _session(monkeypatch)
    _room_io(session, RoomOptions(video_input=False))
    session.input.set_video_enabled(True)
    assert "cannot enable video input" in caplog.text


async def test_a_handoff_to_a_speech_pipeline_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = await _session(monkeypatch)
    _room_io(session, RoomOptions())
    before = session._agent
    with pytest.raises(RuntimeError, match="room_media=False"):
        session.update_agent(Agent(instructions="", llm=FakeLLM()))
    assert session._agent is before


async def test_an_agent_task_on_a_speech_pipeline_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, _ = await _session(monkeypatch)
    _room_io(session, RoomOptions())
    with pytest.raises(RuntimeError, match="room_media=False"):
        await session._update_activity(
            Agent(instructions="", llm=FakeLLM()), previous_activity="pause"
        )


async def test_a_handoff_that_keeps_the_model_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = await _session(monkeypatch)
    _room_io(session, RoomOptions())
    assert session._handoff_refusal(Agent(instructions="")) is None


async def test_a_handoff_to_another_room_model_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = await _session(monkeypatch)
    _room_io(session, RoomOptions())
    assert session._handoff_refusal(Agent(instructions="", llm=_gemini())) is None


async def test_without_room_media_any_handoff_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = await _session(monkeypatch, room_media=False)
    assert session._handoff_refusal(Agent(instructions="", llm=FakeLLM())) is None


async def test_a_tool_that_returns_a_refused_agent_tells_the_model(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    session = AgentSession(
        llm=FakeLLM(
            fake_responses=[
                FakeLLMResponse(
                    type="llm",
                    input="billing please",
                    content="",
                    ttft=0,
                    duration=0,
                    tool_calls=[FunctionToolCall(name="transfer", arguments="{}", call_id="1")],
                )
            ]
        )
    )

    class _Intake(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="")

        @llm.function_tool
        async def transfer(self) -> Agent:
            """Transfer the caller."""
            return Agent(instructions="")

    intake = _Intake()
    await session.start(intake)
    monkeypatch.setattr(session, "_handoff_refusal", lambda agent: "no way back")
    result = await session.run(user_input="billing please")
    [output] = [ev.item for ev in result.events if ev.type == "function_call_output"]
    assert output.is_error
    assert session.current_agent is intake
    assert "no way back" in caplog.text
    await session.aclose()


# the connection


class _WS:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.session: inference_gpt_live.DuplexSession | None = None

    async def send_str(self, data: str) -> None:
        event = json.loads(data)
        self.sent.append(event)
        assert self.session is not None
        if event["type"] == "session.start":
            self.session._handle_event({"type": "session.started", "session": {"id": "live_test"}})
        elif event["type"] == "session.close":
            self.session._handle_event(
                {"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 0}}
            )

    async def receive(self) -> None:
        await asyncio.Event().wait()

    async def close(self) -> None:
        pass


def _connected(
    monkeypatch: pytest.MonkeyPatch, media: RoomMedia | None
) -> tuple[inference_gpt_live.DuplexSession, _WS]:
    ws = _WS()

    async def _create_ws_conn(self: Any) -> _WS:
        ws.session = self
        return ws

    monkeypatch.setattr(gpt_live_model.GPTLiveSession, "_create_ws_conn", _create_ws_conn)
    model = _model(base_url="https://gateway.test/v1")
    model._room_media = media
    return model.session(), ws


def _claims(headers: dict[str, str]) -> dict[str, Any]:
    token = headers["Authorization"].removeprefix("Bearer ")
    claims: dict[str, Any] = jwt.decode(token, _SECRET, algorithms=["HS256"])
    return claims


async def test_room_media_connects_to_its_own_route(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = _connected(monkeypatch, _media(_Room()))
    url, headers = session._create_ws_url_and_headers()
    assert url.split("?")[0].endswith("/v1/rtc")
    claims = _claims(headers)
    assert claims["video"]["roomJoin"] is True
    assert claims["video"]["room"] == "room-1"
    assert "roomAdmin" not in claims["video"]
    assert claims["sub"] == "agent-1"
    assert claims["inference"] == {"perform": True}
    await session.aclose()


async def test_without_a_room_the_route_and_token_are_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session, _ = _connected(monkeypatch, None)
    url, headers = session._create_ws_url_and_headers()
    assert url.split("?")[0].endswith("/v1/live/sessions")
    assert "roomJoin" not in _claims(headers).get("video", {})
    await session.aclose()


async def _started(monkeypatch: pytest.MonkeyPatch, media: RoomMedia) -> tuple[Any, _WS]:
    session, ws = _connected(monkeypatch, media)
    await session._update_session(instructions="hi", chat_ctx=llm.ChatContext.empty(), tools=[])
    await _settle()
    return session, ws


async def test_the_session_starts_with_the_callers_tracks(monkeypatch: pytest.MonkeyPatch) -> None:
    room = _Room(_participant("caller", _Publication("TR_mic", _MIC)))
    session, ws = await _started(monkeypatch, _media(room))
    assert ws.sent[0]["type"] == "session.start"
    assert ws.sent[0]["livekit"] == {
        "audio_track_sid": "TR_mic",
        "video_track_sid": "",
        "output_audio_enabled": True,
    }
    await session.aclose()


async def test_nothing_connects_before_there_is_a_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    media = _media(_Room())
    arrived = asyncio.Event()
    media._wait_for_caller = arrived.wait  # type: ignore[assignment]
    session, ws = await _started(monkeypatch, media)
    assert ws.sent == []
    arrived.set()
    await _settle()
    assert ws.sent[0]["type"] == "session.start"
    await session.aclose()


async def _closes_at_once(session: llm.DuplexSession) -> None:
    # not wait_for: aclose swallows the cancellation a timeout there would rely on
    closing = asyncio.create_task(session.aclose())
    done, _ = await asyncio.wait([closing], timeout=0.5)
    assert done, "still waiting for a caller"


async def test_closing_before_there_is_a_caller_does_not_wait_for_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    media = _media(_Room())
    media._wait_for_caller = asyncio.Event().wait  # type: ignore[assignment]
    session, ws = await _started(monkeypatch, media)
    await _closes_at_once(session)
    assert ws.sent == []


async def test_closing_leaves_the_shared_wait_for_the_caller_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    media, linked = _media(_Room()), asyncio.Event()
    others = asyncio.create_task(linked.wait())
    media._wait_for_caller = lambda: asyncio.shield(others)  # type: ignore[assignment,return-value]
    session, _ = await _started(monkeypatch, media)
    await _closes_at_once(session)
    linked.set()
    assert await others


async def test_muting_the_model_reaches_the_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    media = _media(_Room(_participant("caller", _Publication("TR_mic", _MIC))))
    session, ws = await _started(monkeypatch, media)
    media.set_output_enabled(False)
    await _settle()
    assert ws.sent[-1]["type"] == "livekit.tracks.update"
    assert ws.sent[-1]["output_audio_enabled"] is False
    assert ws.sent[-1]["audio_track_sid"] == "TR_mic"
    await session.aclose()


async def test_a_track_change_reaches_the_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    room = _Room(_participant("caller", _Publication("TR_mic", _MIC)))
    media = _media(room)
    session, ws = await _started(monkeypatch, media)
    media.set_audio_enabled(False)
    await _settle()
    assert ws.sent[-1]["type"] == "livekit.tracks.update"
    assert ws.sent[-1]["audio_track_sid"] == ""
    await session.aclose()


async def test_a_closed_session_stops_following_the_room(monkeypatch: pytest.MonkeyPatch) -> None:
    room = _Room(_participant("caller", _Publication("TR_mic", _MIC)))
    media = _media(room)
    session, ws = await _started(monkeypatch, media)
    await session.aclose()
    sent = len(ws.sent)
    media.set_audio_enabled(False)
    await _settle()
    assert len(ws.sent) == sent


async def test_audio_is_never_uploaded(monkeypatch: pytest.MonkeyPatch) -> None:
    session, ws = await _started(monkeypatch, _media(_Room()))
    session.push_audio(rtc.AudioFrame(b"\0\0" * 2400, 24000, 1, 2400))
    await _settle()
    assert all(e["type"] != "session.input_audio.append" for e in ws.sent)
    await session.aclose()


async def test_the_callers_turn_ends_once_their_words_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = await _started(monkeypatch, _media(_Room()))
    turns: list[str] = []
    session.on(
        "input_audio_transcription_completed",
        lambda ev: turns.append(ev.transcript) if ev.is_final else None,
    )
    session._handle_event(
        {"type": "session.input_transcript.delta", "delta": "hello", "start_ms": 0, "end_ms": 200}
    )
    assert turns == []
    await asyncio.sleep(gpt_live_model._FALLBACK_SILENCE_MS / 1000 + 0.1)
    assert [t.strip() for t in turns] == ["hello"]
    await session.aclose()


def _error(code: str) -> dict[str, Any]:
    body = {"type": "invalid_request_error", "code": code, "message": "publish H.264"}
    return {"type": "error", "error": body}


async def test_an_unusable_track_is_a_warning_not_a_model_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    session, _ = await _started(monkeypatch, _media(_Room()))
    errors: list[Any] = []
    session.on("error", errors.append)
    session._handle_event(_error("unsupported_video_codec"))
    assert errors == []
    assert "publish H.264" in caplog.text
    await session.aclose()


async def test_other_errors_still_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = await _started(monkeypatch, _media(_Room()))
    errors: list[Any] = []
    session.on("error", errors.append)
    session._handle_event(_error("something_else"))
    assert len(errors) == 1
    await session.aclose()


# Gemini on the same route


async def _gemini_started(
    monkeypatch: pytest.MonkeyPatch, media: RoomMedia
) -> tuple[inference.GeminiLiveDuplexSession, _FakeHTTPSession]:
    http = _FakeHTTPSession()
    model = _gemini(base_url="https://gateway.test/v1", http_session=http)
    model._room_media = media
    return await _start(model, http), http


async def test_gemini_connects_to_the_room_route(monkeypatch: pytest.MonkeyPatch) -> None:
    session, http = await _gemini_started(monkeypatch, _media(_Room()))
    url, headers = http.connections[0]
    assert url == "wss://gateway.test/v1/rtc?model=google%2Fgemini-live-duplex-1"
    assert _claims(headers)["video"]["room"] == "room-1"
    assert _claims(headers)["sub"] == "agent-1"
    await session.aclose()


async def test_gemini_starts_with_the_callers_tracks(monkeypatch: pytest.MonkeyPatch) -> None:
    room = _Room(
        _participant("caller", _Publication("TR_mic", _MIC), _Publication("TR_cam", _CAMERA))
    )
    session, http = await _gemini_started(monkeypatch, _media(room, takes_video=True))
    [create] = http.ws.of_type("interaction.create")
    assert create["livekit"] == {
        "audio_track_sid": "TR_mic",
        "video_track_sid": "TR_cam",
        "output_audio_enabled": True,
    }
    await session.aclose()


async def test_gemini_hears_of_track_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    media = _media(_Room(_participant("caller", _Publication("TR_mic", _MIC))))
    session, http = await _gemini_started(monkeypatch, media)
    media.set_output_enabled(False)
    await asyncio.sleep(0.001)
    [update] = http.ws.of_type("livekit.tracks.update")
    assert update["audio_track_sid"] == "TR_mic"
    assert update["output_audio_enabled"] is False
    await session.aclose()


async def test_gemini_gets_no_audio_from_the_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    session, http = await _gemini_started(monkeypatch, _media(_Room()))
    session.push_audio(rtc.AudioFrame(b"\0\0" * 2400, 24000, 1, 2400))
    await asyncio.sleep(2)
    assert http.ws.of_type("input.audio.append") == []
    await session.aclose()


async def test_gemini_closes_before_there_is_a_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    media = _media(_Room())
    media._wait_for_caller = asyncio.Event().wait  # type: ignore[assignment]
    session, http = await _gemini_started(monkeypatch, media)
    await _closes_at_once(session)
    assert http.connections == []


async def test_gemini_may_take_a_while_to_connect(monkeypatch: pytest.MonkeyPatch) -> None:
    http = _FakeHTTPSession()
    model = _gemini(base_url="https://gateway.test/v1", http_session=http)
    model._room_media = _media(_Room())
    pong = aiohttp.WSMessage(aiohttp.WSMsgType.PONG, b"", None)
    http.ws.ping = AsyncMock(side_effect=lambda: http.ws.incoming.put_nowait(pong))  # type: ignore[method-assign]
    session = model.session()
    await session._update_session(instructions="Be brief.")
    await asyncio.sleep(20)
    session._handle_event({"event_type": "interaction.connected"})
    await asyncio.sleep(20)
    assert len(http.connections) == 1
    await session.aclose()


async def test_gemini_warns_about_an_unusable_track(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    session, _ = await _gemini_started(monkeypatch, _media(_Room()))
    errors: list[Any] = []
    session.on("error", errors.append)
    error = {"code": "unsupported_video_codec", "message": "publish VP8"}
    session._handle_event({"event_type": "error", "error": error, "livekit": {}})
    assert errors == []
    assert "publish VP8" in caplog.text
    await session.aclose()


async def test_gemini_reports_other_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = await _gemini_started(monkeypatch, _media(_Room()))
    errors: list[Any] = []
    session.on("error", errors.append)
    session._handle_event({"event_type": "error", "error": {"code": "other", "message": "m"}})
    assert len(errors) == 1
    await session.aclose()


# speech the agent only reads


@pytest.fixture
async def in_room() -> Any:
    model = _FakeDuplexModel()
    session = llm.DuplexRealtimeAdapter(model).session()
    fake = model.session_obj
    assert fake is not None
    type(fake)._media_in_room = property(lambda _: True)  # type: ignore[method-assign,assignment]
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)
    yield fake, generations
    await session.aclose()
    del type(fake)._media_in_room


async def test_words_alone_make_a_generation(in_room: Any) -> None:
    fake, generations = in_room
    fake.say("Hello", start_ms=0, end_ms=200)
    fake.say(" there", start_ms=200, end_ms=400)
    await asyncio.sleep(5)
    assert len(generations) == 1
    assert await _read(generations[0]) == (0, "Hello there")


async def test_a_long_pause_starts_another_generation(in_room: Any) -> None:
    fake, generations = in_room
    fake.say("One.", start_ms=0, end_ms=200)
    await asyncio.sleep(5)
    fake.say("Two.", start_ms=5000, end_ms=5200)
    await asyncio.sleep(5)
    assert [(await _read(g))[1] for g in generations] == ["One.", "Two."]
