from __future__ import annotations

import asyncio
import json
import os
from contextlib import aclosing
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from spatius import (
    AvatarDetail,
    AvatarSDKError,
    AvatarSDKErrorCode,
    LiveKitTransportConfig,
    PrismSession,
    SpectrumSession,
)

from livekit import api, rtc
from livekit.agents import Agent, AgentSession, UserStateChangedEvent, llm
from livekit.agents.voice.room_io import ATTRIBUTE_PUBLISH_ON_BEHALF
from livekit.plugins.spatius import AvatarSession, SpatiusException
from tests.fake_llm import FakeLLM, FakeLLMResponse
from tests.fake_tts import FakeTTS

pytestmark = pytest.mark.unit


def test_extra_params_are_copied() -> None:
    params = {"server_post_process": "false"}

    with patch.dict(
        os.environ,
        {
            "SPATIUS_API_KEY": "test-key",
            "SPATIUS_APP_ID": "test-app",
            "SPATIUS_AVATAR_ID": "test-avatar",
        },
    ):
        session = AvatarSession(extra_params=params)

    params["server_post_process"] = "true"

    assert session._extra_params == {"server_post_process": "false"}


@pytest.mark.parametrize("spectrum", [False, True], ids=["default-prism", "spectrum"])
async def test_sdk_session_uses_room_transport_and_extra_params(spectrum: bool) -> None:
    sdk_class = SpectrumSession if spectrum else PrismSession
    api_key = "test-key-with-at-least-thirty-two-characters"
    api_secret = "test-secret-with-at-least-thirty-two-characters"
    room = MagicMock()
    room.name = "test-room"
    room.local_participant.identity = "test-agent"
    agent_session = MagicMock()
    agent_session.output = MagicMock()

    with (
        patch.dict(
            os.environ,
            {
                "SPATIUS_API_KEY": "test-key",
                "SPATIUS_APP_ID": "test-app",
                "SPATIUS_AVATAR_ID": "test-avatar",
            },
        ),
        patch("livekit.plugins.spatius.avatar.BaseAvatarSession.start", new=AsyncMock()),
        patch("livekit.plugins.spatius.avatar.QueueAudioOutput") as queue_audio,
        patch.object(sdk_class, "init", new_callable=AsyncMock),
        patch.object(sdk_class, "start", new_callable=AsyncMock),
        patch.object(
            SpectrumSession, "get_avatar_detail", return_value=AvatarDetail(("calm",), "calm")
        ),
        patch.object(sdk_class, "close", new_callable=AsyncMock),
    ):
        queue_audio.return_value.start = AsyncMock()
        queue_audio.return_value.aclose = AsyncMock()
        queue_audio.return_value.on = MagicMock()
        session = AvatarSession(
            **({"model": "spectrum"} if spectrum else {}),
            extra_params={"server_post_process": "false"},
            sample_rate=24_000,
        )
        await session.start(
            agent_session,
            room,
            livekit_url="wss://livekit.example.com",
            livekit_api_key=api_key,
            livekit_api_secret=api_secret,
        )

        try:
            sdk = session._spatius_session
            assert isinstance(sdk, sdk_class)
            assert sdk.config.extra_params == {"server_post_process": "false"}
            if spectrum:
                transport = sdk.config.transport
                assert isinstance(transport, LiveKitTransportConfig)
                assert transport.agent_identity == "test-agent"
                assert transport.url == "wss://livekit.example.com"
                token = transport.token
            else:
                assert session.available_emotions == ()
                with pytest.raises(SpatiusException, match="Spectrum"):
                    session.expression_tool()
                egress = sdk.config.livekit_egress
                assert egress.room_name == "test-room"
                assert egress.extra_attributes["livekit_agent_identity"] == "test-agent"
                token = egress.api_token
            claims = api.TokenVerifier(api_key, api_secret).verify(token)
            assert claims.video.room == "test-room"
            assert claims.identity == session.avatar_identity
            assert claims.attributes[ATTRIBUTE_PUBLISH_ON_BEHALF] == "test-agent"
        finally:
            await session.aclose()


@pytest.mark.parametrize(
    ("tts_rate", "options", "expected"),
    [
        (22050, {}, 24000),
        (22050, {"model": "spectrum"}, 24000),
        (48000, {}, 48000),
        (22050, {"audio_format": "pcm_s16le"}, 22050),
        (22050, {"sample_rate": 16000}, 16000),
    ],
)
async def test_avatar_matches_output_rate_to_encoder(tts_rate, options, expected):
    session = AgentSession(tts=FakeTTS(sample_rate=tts_rate))
    avatar = AvatarSession(api_key="key", app_id="app", avatar_id="avatar", **options)
    room = MagicMock()
    room.name = "room"
    room.local_participant.identity = "agent"
    sdk = SpectrumSession if options.get("model") == "spectrum" else PrismSession
    with (
        patch.object(sdk, "init"),
        patch.object(sdk, "start"),
        patch.object(sdk, "close"),
        patch.object(SpectrumSession, "get_avatar_detail", return_value=AvatarDetail((), "")),
    ):
        async with aclosing(avatar):
            await avatar.start(
                session,
                room,
                livekit_url="wss://room.test",
                livekit_api_key="key",
                livekit_api_secret="s" * 32,
            )
            assert avatar._spatius_session.config.sample_rate == expected
            assert session.output.audio.sample_rate == expected


async def test_explicit_unsupported_opus_rate_is_rejected() -> None:
    avatar = AvatarSession(api_key="key", app_id="app", avatar_id="avatar", sample_rate=22050)
    with pytest.raises(SpatiusException, match="22050"):
        await avatar.start(
            AgentSession(),
            MagicMock(),
            livekit_url="wss://room.test",
            livekit_api_key="key",
            livekit_api_secret="s" * 32,
        )


async def _start_spectrum(session: AgentSession, sdk: MagicMock, rpc: dict) -> AvatarSession:
    room = MagicMock()
    room.local_participant.identity = "agent"
    room.local_participant.register_rpc_method.side_effect = rpc.__setitem__
    avatar = AvatarSession(model="spectrum", api_key="key", app_id="app", avatar_id="avatar")
    with patch("livekit.plugins.spatius.avatar.new_spectrum_session", return_value=sdk):
        await avatar.start(
            session,
            room,
            livekit_url="wss://room.test",
            livekit_room_name="room",
            livekit_api_key="key",
            livekit_api_secret="s" * 32,
        )
    return avatar


@pytest.mark.parametrize("method", ["init", "start"])
async def test_startup_preserves_sdk_error_after_cleanup(method: str) -> None:
    sdk = MagicMock(spec=SpectrumSession)
    error = AvatarSDKError(
        AvatarSDKErrorCode.avatarVersionMismatch,
        "Please select a Spectrum avatar.",
        server_code="AVATAR_VERSION_MISMATCH" if method == "init" else "4012",
    )
    getattr(sdk, method).side_effect = error
    with pytest.raises(SpatiusException) as caught:
        await _start_spectrum(AgentSession(), sdk, {})
    assert str(caught.value) == "avatarVersionMismatch: Please select a Spectrum avatar."
    assert caught.value.__cause__ is error
    sdk.close.assert_awaited_once()


@pytest.mark.parametrize(
    "failure", ["interrupt_timeout", "begin_reply", "send_audio", "speech_start"]
)
async def test_spectrum_failure_stops_the_agent_instead_of_hanging_playout(failure: str) -> None:
    session = AgentSession()
    closed = asyncio.Event()
    session.on("close", lambda _: closed.set())
    sdk = MagicMock(spec=SpectrumSession)
    sdk.get_avatar_detail.return_value = AvatarDetail(("calm",), "calm")
    avatar = await _start_spectrum(session, sdk, {})

    async def frames():
        yield rtc.AudioFrame.create(24000, 1, 480)

    try:
        await session.start(Agent(instructions="Greet guests."))
        if failure == "speech_start":
            sdk.user_speak_start.side_effect = ConnectionError()
            session.emit(
                "user_state_changed",
                UserStateChangedEvent(old_state="listening", new_state="speaking"),
            )
        elif failure in ("begin_reply", "send_audio"):
            getattr(sdk, failure).side_effect = ConnectionError()
            speech = session.say("Hello", audio=frames())
            avatar.set_reply_expression("calm", speech_handle=speech)
        else:
            sent = asyncio.Event()
            sdk.send_audio.side_effect = lambda audio, end: sent.set() if end else None
            speech = session.say("Hello", audio=frames())
            await asyncio.wait_for(sent.wait(), 1)
            # The worker never acknowledges the interrupt.
            with patch("livekit.plugins.spatius.avatar._CLEAR_BUFFER_TIMEOUT", 0):
                await asyncio.wait_for(speech.interrupt(), 1)
            sdk.interrupt.assert_awaited_once()

        await asyncio.wait_for(closed.wait(), 1)
        assert session.output.audio is None
        with pytest.raises(RuntimeError, match="isn't running"):
            session.say("Next reply", audio=frames())
    finally:
        await session.aclose()
        await avatar.aclose()


@pytest.mark.parametrize("overlap", ["backchannel", "barge-in", "greeting"])
async def test_spectrum_forwards_speech_boundaries_without_cutting_off_playback(overlap):
    interrupt = overlap == "barge-in"
    agent = AgentSession()
    rpc = {}
    sdk = MagicMock(spec=SpectrumSession)
    sent = asyncio.Queue()
    sdk.user_speak_start.side_effect = lambda: sent.put_nowait("start")
    sdk.user_speak_end.side_effect = lambda: sent.put_nowait("end")
    sdk.send_audio.side_effect = lambda audio, end: sent.put_nowait("flush" if end else "audio")
    sdk.interrupt.side_effect = lambda: sent.put_nowait("interrupt")

    def speech(speaking):
        agent.emit(
            "user_state_changed",
            UserStateChangedEvent(
                old_state="listening" if speaking else "speaking",
                new_state="speaking" if speaking else "listening",
            ),
        )

    async def expect(*events):
        for event in events:
            assert await asyncio.wait_for(sent.get(), 1) == event

    async with aclosing(await _start_spectrum(agent, sdk, rpc)) as avatar:
        audio = agent.output.audio
        frame = rtc.AudioFrame.create(24000, 1, 480)
        speech(True)
        await expect("start")  # sent while listening, not delayed until the first reply frame
        if overlap != "greeting":
            speech(False)
        await audio.capture_frame(frame)
        audio.flush()
        await expect("end", "audio", "flush")

        if overlap != "greeting":
            speech(True)
            speech(False)  # the user stopped while the previous reply was still playing
        if interrupt:
            audio.clear_buffer()
            await expect("interrupt")
            await audio.capture_frame(frame)  # replacement must wait for the remote stop
            audio.flush()
        await asyncio.sleep(0)
        assert sent.empty()
        assert (
            rpc["lk.playback_finished"](
                MagicMock(
                    caller_identity=avatar.avatar_identity,
                    payload=json.dumps({"interrupted": interrupt, "playback_position": 0.1}),
                )
            )
            == "ok"
        )
        if interrupt:
            await expect("start", "end")
        else:
            if overlap == "greeting":
                await expect("start")
                speech(False)
                await expect("end")
            await audio.capture_frame(frame)  # a text-only reply needs no speech boundaries
            audio.flush()
        await expect("audio", "flush")
        sdk.begin_reply.assert_not_called()
    speech(True)
    await asyncio.sleep(0)
    assert sent.empty()


async def test_expression_tool_selects_only_its_own_spoken_reply() -> None:
    @llm.function_tool
    async def lookup() -> str:
        """Check the booking."""
        return "confirmed"

    label = "Warm Welcome"
    call = llm.FunctionToolCall(
        name="set_reply_expression", arguments=json.dumps({"emotion": label}), call_id="c1"
    )
    model = FakeLLM(
        fake_responses=[
            FakeLLMResponse(
                input="Hello",
                content="Let me check.",
                tool_calls=[llm.FunctionToolCall(name="lookup", arguments="{}", call_id="c0")],
                ttft=0,
                duration=0,
            ),
            FakeLLMResponse(input="confirmed", content="", tool_calls=[call], ttft=0, duration=0),
            FakeLLMResponse(
                input=f"Selected {label} for this reply. Continue with the spoken answer.",
                content="Welcome!",
                ttft=0,
                duration=0,
            ),
        ]
    )
    session = AgentSession(llm=model, tts=FakeTTS(fake_audio_duration=0.08))
    rpc = {}
    sdk = MagicMock(spec=SpectrumSession)
    sdk.get_avatar_detail.return_value = AvatarDetail(("Neutral", label), "Neutral")
    events = []
    sdk.begin_reply.side_effect = lambda emotion: events.append(emotion)

    def play(audio, end):
        events.append("end" if end else "audio")
        if end:
            rpc["lk.playback_finished"](
                MagicMock(
                    caller_identity=avatar.avatar_identity,
                    payload='{"playback_position":0.08,"interrupted":false}',
                )
            )

    sdk.send_audio.side_effect = play
    async with aclosing(await _start_spectrum(session, sdk, rpc)) as avatar, aclosing(session):
        tool = avatar.expression_tool()
        assert avatar.available_emotions == ("Neutral", label)
        schema = tool.info.raw_schema
        assert schema["parameters"]["properties"]["emotion"]["enum"] == ["Neutral", label]
        await session.start(Agent(instructions="Greet guests.", tools=[lookup, tool]))
        reply = session.generate_reply(user_input="Hello")
        await asyncio.wait_for(asyncio.shield(reply), 5)
        assert events[0] == "audio" and events.count("end") == 2
        second = events.index("end") + 1
        assert events[second : second + 2] == [label, "audio"]
        assert events.count(label) == 1 and events[-1] == "end"
        events.clear()
        cancelled = session.say("Cancelled reply.")
        with pytest.raises(SpatiusException, match="Unsupported emotion"):
            avatar.set_reply_expression("not on this avatar", speech_handle=cancelled)
        avatar.set_reply_expression(label, speech_handle=cancelled)
        await asyncio.wait_for(asyncio.shield(cancelled.interrupt()), 5)
        assert not events
        await asyncio.wait_for(asyncio.shield(session.say("Another reply.")), 5)
        assert events[0] == "audio" and set(events) == {"audio", "end"}
