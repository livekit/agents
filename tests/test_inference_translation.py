from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from typing import Any

import aiohttp
import pytest

from livekit.agents import inference
from livekit.agents.beta.translation import (
    InputTranscript,
    OutputSpeechStopped,
    OutputTranscript,
    TranslatedAudioFrame,
    TranslationModelError,
)

pytestmark = pytest.mark.unit

_MODEL = "google/gemini-4-live-translate"
# 10ms of 24kHz mono PCM16
_PCM = b"\x01\x00" * 240


class _Socket:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self._inbox: asyncio.Queue[SimpleNamespace] = asyncio.Queue()

    async def send_str(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def receive(self) -> SimpleNamespace:
        return await self._inbox.get()

    async def close(self) -> None:
        self.closed = True
        self._inbox.put_nowait(SimpleNamespace(type=aiohttp.WSMsgType.CLOSED, data=None))

    def reply(self, msg_type: str, **fields: Any) -> None:
        payload = json.dumps({"type": msg_type, **fields})
        self._inbox.put_nowait(SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=payload))

    def updates(self) -> list[dict[str, Any]]:
        return [e["session"] for e in self.sent if e["type"] == "session.update"]


class _Gateway:
    def __init__(self) -> None:
        self.sockets: list[_Socket] = []

    async def ws_connect(self, *, url: str, headers: dict[str, str], **_kwargs: object) -> _Socket:
        socket = _Socket()
        self.sockets.append(socket)
        return socket


async def _next(stream: Any) -> Any:
    return await asyncio.wait_for(anext(stream), timeout=1.0)


async def _until(condition: Any) -> None:
    async with asyncio.timeout(1.0):
        while not condition():
            await asyncio.sleep(0.005)


def _model(gateway: _Gateway, **kwargs: Any) -> inference.TranslationModel:
    return inference.TranslationModel(
        _MODEL,
        target_language=kwargs.pop("target_language", "es"),
        api_key="key",
        api_secret="secret",
        http_session=gateway,  # type: ignore[arg-type]
        **kwargs,
    )


async def _connected(gateway: _Gateway, **kwargs: Any) -> tuple[Any, _Socket]:
    session = _model(gateway, **kwargs).session()
    await _until(lambda: gateway.sockets and gateway.sockets[0].sent)
    return session, gateway.sockets[0]


def _translate_phrase(socket: _Socket, response_id: str, text: str) -> None:
    item_id = f"item_{response_id}"
    socket.reply(
        "response.created",
        response={"id": response_id, "object": "realtime.response", "status": "in_progress"},
    )
    socket.reply(
        "response.output_item.added",
        response_id=response_id,
        output_index=0,
        item={"id": item_id, "type": "message", "role": "assistant", "content": []},
    )
    socket.reply(
        "response.content_part.added",
        response_id=response_id,
        item_id=item_id,
        output_index=0,
        content_index=0,
        part={"type": "audio", "transcript": ""},
    )
    socket.reply(
        "response.output_audio.delta",
        response_id=response_id,
        item_id=item_id,
        output_index=0,
        content_index=0,
        delta=base64.b64encode(_PCM).decode(),
    )
    socket.reply(
        "response.output_audio_transcript.delta",
        response_id=response_id,
        item_id=item_id,
        output_index=0,
        content_index=0,
        delta=text,
    )
    socket.reply(
        "response.done",
        response={"id": response_id, "object": "realtime.response", "status": "completed"},
    )


async def test_session_sends_the_target_and_no_conversation() -> None:
    gateway = _Gateway()
    session, socket = await _connected(gateway)
    try:
        (update,) = socket.updates()
        assert update["audio"]["output"]["language"] == "es"
        # no prebuilt voice, so the model speaks in the speaker's own
        assert "voice" not in update["audio"]["output"]
        assert "model" not in update
        assert "instructions" not in update
    finally:
        await session.aclose()


def test_region_restriction_reaches_the_realtime_model() -> None:
    model = _model(_Gateway(), region_restrictions="eu")

    assert model._realtime_model._inference_opts.region_restriction == "eu"


async def test_prebuilt_voice_is_sent() -> None:
    gateway = _Gateway()
    session, socket = await _connected(gateway, voice="Puck")
    try:
        assert socket.updates()[0]["audio"]["output"]["voice"] == "Puck"
    finally:
        await session.aclose()


async def test_retargeting_updates_the_running_session_and_survives_reconnect() -> None:
    gateway = _Gateway()
    session, socket = await _connected(gateway)
    try:
        session.update_options(target_language="ja")
        session.update_options(target_language="ja")
        await _until(lambda: len(socket.updates()) == 2)
        await asyncio.sleep(0.02)

        assert socket.updates()[1] == {"type": "realtime", "audio": {"output": {"language": "ja"}}}
        full = session._rt._create_session_update_event()["session"]
        assert full["audio"]["output"]["language"] == "ja"
        # a tools-only update carries no audio to put the language in
        assert "audio" not in session._rt._create_tools_update_event([])["session"]
    finally:
        await session.aclose()


async def test_a_translated_phrase_is_one_segment_with_its_transcript() -> None:
    gateway = _Gateway()
    session, socket = await _connected(gateway)
    transcripts: list[OutputTranscript] = []
    session.on("output_transcript", transcripts.append)
    try:
        _translate_phrase(socket, "resp_1", "Hola")
        _translate_phrase(socket, "resp_2", "adiós")

        stream = aiter(session.audio_stream)
        events = [await _next(stream) for _ in range(4)]
        assert [type(e) for e in events] == [
            TranslatedAudioFrame,
            OutputSpeechStopped,
            TranslatedAudioFrame,
            OutputSpeechStopped,
        ]
        assert isinstance(events[0], TranslatedAudioFrame)
        assert events[0].frame.data.tobytes() == _PCM
        assert [(t.text, t.is_final) for t in transcripts] == [
            ("Hola", False),
            ("", True),
            ("adiós", False),
            ("", True),
        ]
    finally:
        await session.aclose()


async def test_input_transcription_streams_whole() -> None:
    gateway = _Gateway()
    session, socket = await _connected(gateway)
    transcripts: list[InputTranscript] = []
    session.on("input_transcript", transcripts.append)
    try:
        for delta in ("Hello", " there"):
            socket.reply(
                "conversation.item.input_audio_transcription.delta",
                item_id="user_1",
                content_index=0,
                delta=delta,
            )
        socket.reply(
            "conversation.item.input_audio_transcription.completed",
            item_id="user_1",
            content_index=0,
            transcript="Hello there",
        )
        await _until(lambda: len(transcripts) == 3)
        assert [(t.text, t.is_final) for t in transcripts] == [
            ("Hello", False),
            ("Hello there", False),
            ("Hello there", True),
        ]
    finally:
        await session.aclose()


async def test_session_keeps_no_history_to_replay() -> None:
    gateway = _Gateway()
    session, socket = await _connected(gateway)
    try:
        socket.reply(
            "conversation.item.added",
            previous_item_id=None,
            item={
                "id": "user_1",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_audio", "transcript": "Hello"}],
            },
        )
        _translate_phrase(socket, "resp_1", "Hola")
        stream = aiter(session.audio_stream)
        await _next(stream)
        await _next(stream)

        # a reconnection replays the history, and the gateway refuses conversation items on
        # a translate model
        assert session._rt.chat_ctx.items == []
    finally:
        await session.aclose()


async def test_gateway_error_is_a_translation_error() -> None:
    gateway = _Gateway()
    session, socket = await _connected(gateway)
    errors: list[TranslationModelError] = []
    session.on("error", errors.append)
    try:
        socket.reply(
            "error",
            error={"type": "invalid_request_error", "code": "bad", "message": "bad request"},
        )
        await _until(lambda: errors)
        assert errors[0].recoverable
        assert errors[0].label == "livekit.agents.inference.realtime.translation.TranslationModel"
    finally:
        await session.aclose()


async def test_fatal_gateway_error_still_closes_the_session() -> None:
    gateway = _Gateway()
    session, socket = await _connected(gateway)
    errors: list[TranslationModelError] = []
    session.on("error", errors.append)
    socket.reply(
        "error",
        error={"type": "insufficient_quota", "code": "insufficient_quota", "message": "quota"},
    )
    await _until(lambda: errors)
    assert not errors[-1].recoverable

    await asyncio.wait_for(session.aclose(), timeout=1.0)
    with pytest.raises(StopAsyncIteration):
        await _next(session.audio_stream)


def test_model_reports_its_capabilities() -> None:
    model = inference.TranslationModel(
        _MODEL, target_language="es", api_key="key", api_secret="secret"
    )
    assert model.model == _MODEL
    assert model.provider == "livekit"
    assert model.target_language == "es"
    assert model.source_language is None
    assert model.capabilities.output_segmentation
    assert model.capabilities.retargetable
