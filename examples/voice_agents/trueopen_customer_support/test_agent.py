from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent import (
    DEFAULT_TRUEOPEN_LLM_MODEL,
    CustomerSupportAgent,
    build_session,
    create_stt,
    create_trueopen_llm,
)
from support_desk import SupportDesk
from trueopen_tts import (
    DEFAULT_TRUEOPEN_BASE_URL,
    MAX_TTS_BYTES,
    MAX_TTS_CHARS,
    TrueOpenStreamAdapter,
    TrueOpenTTS,
    create_trueopen_tts,
    utf8_byte_len,
)

from livekit import rtc
from livekit.agents import (
    AgentSession,
    APIConnectOptions,
    APIStatusError,
    llm,
    tts,
    utils,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.voice import io as voice_io
from livekit.plugins import deepgram, openai


class RecordingFakeTTS(tts.TTS):
    """Fake TTS mimicking TrueOpen's strict 200-char / 600-byte and single-concurrency rules."""

    def __init__(
        self,
        *,
        sample_rate: int = 24_000,
        frame_delay_sec: float = 0.0,
        frames_per_chunk: int = 2,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=1,
        )
        self.frame_delay_sec = frame_delay_sec
        self.frames_per_chunk = frames_per_chunk
        self.received_chunks: list[str] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.cancelled_count = 0

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> tts.ChunkedStream:
        return _RecordingFakeTTSStream(tts_engine=self, input_text=text, conn_options=conn_options)


class _RecordingFakeTTSStream(tts.ChunkedStream):
    def __init__(
        self,
        *,
        tts_engine: RecordingFakeTTS,
        input_text: str,
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(tts=tts_engine, input_text=input_text, conn_options=conn_options)
        self._fake = tts_engine

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        if len(self.input_text) > MAX_TTS_CHARS or utf8_byte_len(self.input_text) > MAX_TTS_BYTES:
            raise APIStatusError(
                "input exceeds TrueOpen TTS limit",
                status_code=400,
                request_id="fake-400",
                body=None,
            )

        self._fake.in_flight += 1
        self._fake.max_in_flight = max(self._fake.max_in_flight, self._fake.in_flight)
        if self._fake.in_flight > 1:
            self._fake.in_flight -= 1
            raise APIStatusError(
                "single-concurrency TTS capacity exceeded",
                status_code=429,
                request_id="fake-429",
                body=None,
            )

        self._fake.received_chunks.append(self.input_text)
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._fake.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )
        # 20 ms of 24 kHz mono int16 PCM per frame (480 samples = 960 bytes)
        pcm_silence = bytes(960)
        try:
            for _ in range(self._fake.frames_per_chunk):
                if self._fake.frame_delay_sec > 0:
                    await asyncio.sleep(self._fake.frame_delay_sec)
                output_emitter.push(pcm_silence)
            output_emitter.flush()
        except asyncio.CancelledError:
            self._fake.cancelled_count += 1
            raise
        finally:
            self._fake.in_flight -= 1


@dataclass
class _ScriptStep:
    text: str | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    chunk_delay_sec: float = 0.0


class FakeAudioOutput(voice_io.AudioOutput):
    """Minimal headless AudioOutput sink so AgentSession exercises live TTS and barge-in."""

    def __init__(self, *, sample_rate: int = 24_000) -> None:
        super().__init__(
            label="fake-audio-output",
            capabilities=voice_io.AudioOutputCapabilities(pause=False),
            sample_rate=sample_rate,
        )
        self.frames: list[rtc.AudioFrame] = []
        self._segment_duration = 0.0
        self._active = False
        self.cleared_count = 0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        self._active = True
        self.frames.append(frame)
        self._segment_duration += frame.duration

    def flush(self) -> None:
        super().flush()
        if self._active:
            pos = self._segment_duration
            self._segment_duration = 0.0
            self._active = False
            self.on_playback_finished(playback_position=pos, interrupted=False)

    def clear_buffer(self) -> None:
        self.cleared_count += 1
        if self._active:
            pos = self._segment_duration
            self._segment_duration = 0.0
            self._active = False
            self.on_playback_finished(playback_position=pos, interrupted=True)


class ScriptedFakeLLM(llm.LLM):
    """Deterministic fake LLM for offline multi-turn AgentSession verification."""

    def __init__(self, steps: list[_ScriptStep]) -> None:
        super().__init__()
        self._steps = list(steps)
        self.calls = 0

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> llm.LLMStream:
        del parallel_tool_calls, tool_choice, extra_kwargs
        step = self._steps.pop(0)
        self.calls += 1
        return _ScriptedLLMStream(
            llm_engine=self,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            step=step,
        )


class _ScriptedLLMStream(llm.LLMStream):
    def __init__(
        self,
        *,
        llm_engine: ScriptedFakeLLM,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        conn_options: APIConnectOptions,
        step: _ScriptStep,
    ) -> None:
        super().__init__(llm_engine, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._step = step

    async def _run(self) -> None:
        req_id = utils.shortuuid()
        if self._step.tool_name is not None:
            self._event_ch.send_nowait(
                llm.ChatChunk(
                    id=req_id,
                    delta=llm.ChoiceDelta(
                        role="assistant",
                        tool_calls=[
                            llm.FunctionToolCall(
                                call_id=f"call_{req_id}",
                                name=self._step.tool_name,
                                arguments=json.dumps(self._step.tool_args),
                            )
                        ],
                    ),
                )
            )
        if self._step.text is not None:
            # Emit in small pieces to exercise live streaming tokenization.
            for idx in range(0, len(self._step.text), 18):
                if self._step.chunk_delay_sec > 0:
                    await asyncio.sleep(self._step.chunk_delay_sec)
                piece = self._step.text[idx : idx + 18]
                self._event_ch.send_nowait(
                    llm.ChatChunk(
                        id=req_id,
                        delta=llm.ChoiceDelta(role="assistant", content=piece),
                    )
                )


@pytest.mark.asyncio
async def test_create_trueopen_llm_forwards_enable_thinking_false() -> None:
    model = create_trueopen_llm(api_key="test-placeholder-key")
    try:
        assert model.model == DEFAULT_TRUEOPEN_LLM_MODEL
        assert str(model._client.base_url).rstrip("/") == DEFAULT_TRUEOPEN_BASE_URL
        assert model._opts.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}

        chat_ctx = llm.ChatContext()
        chat_ctx.add_message(role="user", content="Hello")
        stream = model.chat(chat_ctx=chat_ctx)
        assert stream._extra_kwargs["extra_body"] == {
            "chat_template_kwargs": {"enable_thinking": False}
        }
        await stream.aclose()
    finally:
        await model.aclose()


def test_create_stt_provider_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")

    dg = create_stt("deepgram")
    assert isinstance(dg, deepgram.STT)

    oai = create_stt("openai")
    assert isinstance(oai, openai.STT)

    with pytest.raises(ValueError, match="Unsupported STT_PROVIDER"):
        create_stt("unknown-provider")


@pytest.mark.asyncio
async def test_build_session_wires_trueopen_llm_tts_and_turn_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STT_PROVIDER", "deepgram")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "test-placeholder")

    session = build_session(
        trueopen_api_key="test-placeholder-key",
        vad=None,
    )
    try:
        assert isinstance(session.stt, deepgram.STT)
        assert isinstance(session.llm, openai.LLM)
        assert session.llm.model == DEFAULT_TRUEOPEN_LLM_MODEL
        assert str(session.llm._client.base_url).rstrip("/") == DEFAULT_TRUEOPEN_BASE_URL
        assert session.llm._opts.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
        assert isinstance(session.tts, TrueOpenStreamAdapter)

        turn_handling = session.options.turn_handling
        assert turn_handling["turn_detection"] == "vad"
        assert turn_handling["interruption"]["enabled"] is True
        assert turn_handling["preemptive_generation"]["enabled"] is False
        assert turn_handling["preemptive_generation"]["preemptive_tts"] is False
    finally:
        await session.llm.aclose()
        await session.tts.aclose()
        await session.stt.aclose()


def test_support_desk_lifecycle() -> None:
    desk = SupportDesk()
    acct = desk.lookup_account("ALEX.CHEN@EXAMPLE.COM")
    assert acct is not None
    assert "ORD-1043" in acct.orders

    ok, msg = desk.refund_order("ORD-1043", "duplicate charge")
    assert ok is True
    assert "submitted" in msg
    assert desk.lookup_order("ORD-1043").status == "refunded"  # type: ignore[union-attr]

    # Idempotent repeat refund check
    ok_again, msg_again = desk.refund_order("ORD-1043", "duplicate charge")
    assert ok_again is True
    assert "already refunded" in msg_again

    # Non-refundable older annual charge
    ok_old, msg_old = desk.refund_order("ORD-2019", "changed mind")
    assert ok_old is False
    assert "billing ticket" in msg_old

    ticket = desk.create_ticket(
        email="jordan.taylor@example.com",
        summary="Annual refund exception request",
        priority="high",
    )
    assert ticket.ticket_id == "SUP-3001"
    assert ticket.priority == "high"


@pytest.mark.asyncio
async def test_trueopen_tts_chunks_and_serializes_concurrent_calls() -> None:
    fake = RecordingFakeTTS(frame_delay_sec=0.01, frames_per_chunk=2)
    wrapped = TrueOpenTTS(inner=fake)

    long_a = (
        "Thank you for contacting Northstar Cloud Support, "
        + ("this is a very long sentence with no punctuation at all " * 6)
        + "and we appreciate your patience."
    )
    long_b = "\U0001f600" * 180 + " Follow up confirmation message."

    async def collect(text: str) -> list[rtc.AudioFrame]:
        frames: list[rtc.AudioFrame] = []
        async with wrapped.synthesize(text) as stream:
            async for ev in stream:
                frames.append(ev.frame)
        return frames

    frames_a, frames_b = await asyncio.gather(collect(long_a), collect(long_b))

    assert len(frames_a) >= 2
    assert len(frames_b) >= 2
    assert fake.max_in_flight == 1
    for chunk in fake.received_chunks:
        assert len(chunk) <= MAX_TTS_CHARS
        assert utf8_byte_len(chunk) <= MAX_TTS_BYTES


@pytest.mark.asyncio
async def test_headless_multiturn_session_tools_and_chunked_tts() -> None:
    desk = SupportDesk()
    fake_tts = RecordingFakeTTS(frames_per_chunk=2)
    tts_adapter = create_trueopen_tts(inner=fake_tts)

    # 3-turn customer support script including tool calls and an intentionally >200-char reply.
    long_confirmation = (
        "I have submitted your $29.00 refund for duplicate order ORD-1043 right away, "
        "your Pro Monthly subscription on order ORD-1042 remains active with no interruption to your workspace, "
        "and the credit will appear on your original payment method within three to five business days."
    )
    assert len(long_confirmation) > MAX_TTS_CHARS

    fake_llm = ScriptedFakeLLM(
        [
            # Turn 1: look up account, then confirm duplicate order found
            _ScriptStep(
                tool_name="lookup_account",
                tool_args={"email": "alex.chen@example.com"},
            ),
            _ScriptStep(
                text="I see two charges on your account, ORD-1042 and ORD-1043. Would you like me to check ORD-1043?"
            ),
            # Turn 2: inspect order, process refund, deliver >200-char confirmation
            _ScriptStep(
                tool_name="lookup_order",
                tool_args={"order_id": "ORD-1043"},
            ),
            _ScriptStep(
                tool_name="process_refund",
                tool_args={"order_id": "ORD-1043", "reason": "duplicate charge"},
            ),
            _ScriptStep(text=long_confirmation),
            # Turn 3: create escalation ticket for a billing invoice question
            _ScriptStep(
                tool_name="create_support_ticket",
                tool_args={
                    "email": "alex.chen@example.com",
                    "summary": "Customer requested PDF invoice copy",
                    "priority": "normal",
                },
            ),
            _ScriptStep(
                text="I opened ticket SUP-3001 for your PDF invoice copy. Is there anything else I can help with?"
            ),
        ]
    )

    async with AgentSession(
        llm=fake_llm,
        tts=tts_adapter,
        turn_handling={"interruption": {"enabled": True}},
    ) as session:
        agent = CustomerSupportAgent(desk=desk, greet_on_enter=False)
        await session.start(agent)

        r1 = await session.run(
            user_input="Hi, I was charged twice. My email is alex.chen@example.com."
        )
        r1.expect.next_event().is_function_call(name="lookup_account")
        r1.expect.next_event().is_function_call_output()
        r1.expect.next_event().is_message(role="assistant")
        r1.expect.no_more_events()

        r2 = await session.run(user_input="Yes, please refund order ORD-1043.")
        r2.expect.next_event().is_function_call(name="lookup_order")
        r2.expect.next_event().is_function_call_output()
        r2.expect.next_event().is_function_call(name="process_refund")
        r2.expect.next_event().is_function_call_output()
        r2.expect.next_event().is_message(role="assistant")
        r2.expect.no_more_events()

        r3 = await session.run(user_input="Also please open a ticket to send me a PDF invoice.")
        r3.expect.next_event().is_function_call(name="create_support_ticket")
        r3.expect.next_event().is_function_call_output()
        r3.expect.next_event().is_message(role="assistant")
        r3.expect.no_more_events()

        # Also exercise streaming TTS directly on the >200-char confirmation.
        async with tts_adapter.stream() as tts_stream:
            tts_stream.push_text(long_confirmation)
            tts_stream.end_input()
            emitted_frames = [ev.frame async for ev in tts_stream]

    assert desk.lookup_order("ORD-1043").status == "refunded"  # type: ignore[union-attr]
    assert len(desk.tickets) == 1
    assert desk.tickets[0].ticket_id == "SUP-3001"
    assert len(emitted_frames) >= 4
    assert fake_tts.max_in_flight == 1
    assert len(fake_tts.received_chunks) >= 2
    for chunk in fake_tts.received_chunks:
        assert len(chunk) <= MAX_TTS_CHARS
        assert utf8_byte_len(chunk) <= MAX_TTS_BYTES

    await tts_adapter.aclose()


@pytest.mark.asyncio
async def test_barge_in_interruption_cancels_tts_and_releases_lock() -> None:
    fake_tts = RecordingFakeTTS(frame_delay_sec=0.05, frames_per_chunk=6)
    tts_adapter = create_trueopen_tts(inner=fake_tts)

    multi_sentence = (
        "First sentence of a long response that will be interrupted by the caller. "
        "Second sentence should never be synthesized after barge-in. "
        "Third sentence should also be skipped completely."
    )

    async def speak_until_interrupted() -> int:
        frames_seen = 0
        async with tts_adapter.synthesize(multi_sentence) as stream:
            async for _ in stream:
                frames_seen += 1
        return frames_seen

    task = asyncio.create_task(speak_until_interrupted())
    # Let the first chunk begin synthesizing, then simulate caller barge-in.
    await asyncio.sleep(0.08)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert fake_tts.cancelled_count >= 1
    assert len(fake_tts.received_chunks) == 1

    # Verify the serialization lock was released cleanly and the next turn works immediately.
    next_frames: list[rtc.AudioFrame] = []
    async with tts_adapter.synthesize("Got it, switching to your new question.") as s:
        async for ev in s:
            next_frames.append(ev.frame)

    assert len(next_frames) > 0
    assert sum(frame.duration for frame in next_frames) >= 0.12
    assert all(frame.sample_rate == 24_000 for frame in next_frames)
    assert fake_tts.received_chunks[-1] == "Got it, switching to your new question."
    assert fake_tts.max_in_flight == 1
    await tts_adapter.aclose()


@pytest.mark.asyncio
async def test_agent_session_barge_in_interrupts_active_speech() -> None:
    desk = SupportDesk()
    fake_tts = RecordingFakeTTS(frame_delay_sec=0.05, frames_per_chunk=5)
    tts_adapter = create_trueopen_tts(inner=fake_tts)
    audio_out = FakeAudioOutput(sample_rate=24_000)
    fake_llm = ScriptedFakeLLM(
        [
            _ScriptStep(
                text=(
                    "Let me walk you through every single detail of your billing history. "
                    "Second sentence that should be cut off when the caller barges in. "
                    "Third sentence that should never play."
                ),
                chunk_delay_sec=0.03,
            ),
            _ScriptStep(text="Sure, I can jump straight to your refund status."),
        ]
    )

    async with AgentSession(
        llm=fake_llm,
        tts=tts_adapter,
        turn_handling={"interruption": {"enabled": True}},
    ) as session:
        session.output.audio = audio_out
        agent = CustomerSupportAgent(desk=desk, greet_on_enter=False)
        await session.start(agent)

        speech = session.generate_reply(
            user_input="Tell me everything about my billing history.",
            allow_interruptions=True,
        )
        await asyncio.sleep(0.15)
        await session.interrupt()
        await speech

        assert speech.interrupted is True
        assert audio_out.cleared_count >= 1
        assert len(fake_tts.received_chunks) < 3

        followup = await session.run(user_input="Actually, just check my refund.")
        followup.expect.next_event().is_message(role="assistant")
        followup.expect.no_more_events()

    assert fake_tts.max_in_flight <= 1
    await tts_adapter.aclose()


def test_support_desk_normalizes_spoken_order_ids() -> None:
    desk = SupportDesk()
    for variant in ("ORD-1043", "ord1043", "ORD 1043", "ord_1043"):
        order = desk.lookup_order(variant)
        assert order is not None
        assert order.order_id == "ORD-1043"


@pytest.mark.asyncio
async def test_on_enter_greeting_uses_tts_say_without_llm_call() -> None:
    desk = SupportDesk()
    fake_tts = RecordingFakeTTS(frame_delay_sec=0.0, frames_per_chunk=2)
    tts_adapter = create_trueopen_tts(inner=fake_tts)
    audio_out = FakeAudioOutput(sample_rate=24_000)
    # Empty scripted LLM: any accidental LLM call on greeting would raise IndexError.
    fake_llm = ScriptedFakeLLM([])

    async with AgentSession(
        llm=fake_llm,
        tts=tts_adapter,
        turn_handling={"interruption": {"enabled": True}},
    ) as session:
        session.output.audio = audio_out
        agent = CustomerSupportAgent(desk=desk, greet_on_enter=True)
        await session.start(agent)
        # Allow the greeting TTS task to finish playing out.
        for _ in range(40):
            if fake_tts.received_chunks:
                await asyncio.sleep(0.05)
                break
            await asyncio.sleep(0.05)

    assert len(fake_tts.received_chunks) >= 1
    assert "Northstar Cloud Support" in " ".join(fake_tts.received_chunks)
    assert fake_llm.calls == 0
    await tts_adapter.aclose()
