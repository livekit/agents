import base64
from unittest.mock import AsyncMock

import numpy as np
import pytest
from phonic.types import AudioChunkResponsePayload, GenerateReplyPayload

from livekit import rtc
from livekit.plugins.phonic.realtime import RealtimeModel
from livekit.plugins.phonic.realtime.realtime_model import (
    _decode_mulaw,
    _encode_mulaw,
    _warn_phonic_model_deprecated,
)

pytestmark = pytest.mark.unit


async def test_external_id_is_sent_in_config() -> None:
    model = RealtimeModel(api_key="test", external_id="call-123")
    session = model.session()
    try:
        options = session._build_config_options(system_prompt="", tools_payload=[])
        assert options["external_id"] == "call-123"
    finally:
        await session.aclose()


async def test_external_id_is_omitted_when_not_given() -> None:
    model = RealtimeModel(api_key="test")
    session = model.session()
    try:
        options = session._build_config_options(system_prompt="", tools_payload=[])
        assert "external_id" not in options
    finally:
        await session.aclose()


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, None),
        ({"model": "phonic-1"}, "phonic-1"),
        ({"phonic_model": "phonic_v0_5"}, "phonic-0.5"),
        ({"phonic_model": "phonic_v1"}, "phonic-1"),
        ({"phonic_model": "phonic_v1_1"}, "phonic-1.1"),
        ({"model": "phonic_v1"}, "phonic-1"),
        ({"model": "phonic-latest"}, "phonic-latest"),
        ({"model": "some-future-model"}, "some-future-model"),
        ({"model": "phonic-1.1", "phonic_model": "phonic_v1"}, "phonic-1.1"),
    ],
)
async def test_model_is_sent_as_model(options: dict, expected: str | None) -> None:
    model = RealtimeModel(api_key="test", **options)
    session = model.session()
    try:
        config = session._build_config_options(system_prompt="", tools_payload=[])
        assert config.get("model") == expected
        assert model.model == (expected or "phonic")
        assert "phonic_model" not in config
    finally:
        await session.aclose()


@pytest.mark.parametrize("option", ["model", "phonic_model"])
async def test_updated_model_is_sent_as_model_in_reset(option: str) -> None:
    model = RealtimeModel(api_key="test", model="phonic-1")
    session = model.session()
    try:
        session._socket = AsyncMock()
        session._config_sent = True
        session._ready_to_start.set()
        model.update_options(**{option: "phonic_v1_1"})
        assert session._options_reset_task is not None
        await session._options_reset_task

        config = session._socket.send_reset.call_args.args[0].config
        assert config.model == "phonic-1.1"
        assert model.model == "phonic-1.1"
        assert config.phonic_model is None
    finally:
        session._socket = None
        await session.aclose()


def test_phonic_model_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    _warn_phonic_model_deprecated.cache_clear()
    RealtimeModel(api_key="test", model="phonic-1")
    assert "phonic_model" not in caplog.text
    model = RealtimeModel(api_key="test", phonic_model="phonic_v1")
    model.update_options(phonic_model="phonic_v1_1")
    assert caplog.text.count("`phonic_model` parameter is deprecated") == 1


async def test_session_reconnects_on_abnormal_disconnect() -> None:
    model = RealtimeModel(api_key="test")
    session = model.session()
    try:
        assert session._client._client_wrapper._reconnect_conversation_on_abnormal_disconnect
    finally:
        await session.aclose()


async def test_text_modality_is_sent_in_config() -> None:
    model = RealtimeModel(api_key="test", modalities=["text"])
    session = model.session()
    try:
        options = session._build_config_options(system_prompt="", tools_payload=[])
        assert options["input_modality"] == "text"
        assert options["output_modality"] == "text"
        assert not model.capabilities.audio_output
    finally:
        await session.aclose()


async def test_audio_modality_sends_no_modality_params() -> None:
    model = RealtimeModel(api_key="test")
    session = model.session()
    try:
        options = session._build_config_options(system_prompt="", tools_payload=[])
        assert "input_modality" not in options
        assert "output_modality" not in options
        assert model.capabilities.audio_output
    finally:
        await session.aclose()


async def test_text_modality_sends_typed_turns_as_user_messages() -> None:
    model = RealtimeModel(api_key="test", modalities=["text"])
    session = model.session()
    try:
        session._socket = AsyncMock()
        session._ready_to_start.set()
        session._pending_user_text = "What are your hours?"
        await session._send_generate_reply(GenerateReplyPayload())

        payload = session._socket.send_generate_reply.call_args.args[0]
        assert payload.user_message == "What are your hours?"
        assert payload.system_message is None
    finally:
        session._socket = None
        await session.aclose()


async def test_text_modality_generations_carry_no_audio() -> None:
    model = RealtimeModel(api_key="test", modalities=["text"])
    session = model.session()
    try:
        generation = session._start_new_assistant_turn()
        message = await generation.message_stream.__anext__()
        assert await message.modalities == ["text"]
        assert message.audio_stream.closed
    finally:
        await session.aclose()


async def test_audio_formats_default_to_pcm_24000() -> None:
    session = RealtimeModel(api_key="test").session()
    try:
        options = session._build_config_options(system_prompt="", tools_payload=[])
        assert options["input_format"] == "pcm_24000"
        assert options["output_format"] == "pcm_24000"
    finally:
        await session.aclose()


@pytest.mark.parametrize(
    ("input_format", "output_format", "sent_bytes", "output_rate"),
    [
        ("pcm_16000", "mulaw_8000", 640, 8000),
        ("mulaw_8000", "pcm_44100", 160, 44100),
    ],
)
async def test_audio_follows_each_format(
    input_format: str, output_format: str, sent_bytes: int, output_rate: int
) -> None:
    session = RealtimeModel(
        api_key="test", input_format=input_format, output_format=output_format
    ).session()
    try:
        options = session._build_config_options(system_prompt="", tools_payload=[])
        assert options["input_format"] == input_format
        assert options["output_format"] == output_format

        input_rate = int(input_format.split("_")[1])
        samples = input_rate // 50
        session.push_audio(rtc.AudioFrame(b"\0" * samples * 2, input_rate, 1, samples))
        sent = base64.b64decode(session._send_ch.recv_nowait().audio)
        assert len(sent) == sent_bytes
        assert set(sent) == ({0xFF} if input_format == "mulaw_8000" else {0})

        generation = session._start_new_assistant_turn()
        message = await generation.message_stream.__anext__()
        chunk = bytes(output_rate // 10 * (1 if output_format == "mulaw_8000" else 2))
        session._handle_audio_chunk(
            AudioChunkResponsePayload(audio=base64.b64encode(chunk).decode(), text="hi")
        )
        frame = await message.audio_stream.__anext__()
        text = await message.text_stream.__anext__()
        assert frame.sample_rate == output_rate
        assert frame.duration == pytest.approx(0.1)
        assert text.end_time == pytest.approx(0.1)
    finally:
        await session.aclose()


def test_mulaw_matches_g711() -> None:
    pcm = np.array([0, 32124, -32124, 1000, -1000, 32767, -32768, -3, -4, -5], dtype="<i2")
    encoded = _encode_mulaw(pcm.tobytes())
    assert encoded == bytes([0xFF, 0x80, 0x00, 0xCE, 0x4E, 0x80, 0x00, 0x7F, 0x7F, 0x7E])
    decoded = np.frombuffer(_decode_mulaw(encoded), dtype="<i2")
    assert decoded.tolist() == [0, 32124, -32124, 988, -988, 32124, -32124, 0, 0, -8]
