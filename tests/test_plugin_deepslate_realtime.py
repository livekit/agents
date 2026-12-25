"""Characterization tests for the Deepslate realtime session.

The session runs offline: the core session never connects, its outbound calls are
recorded, and server events are fed by calling the listener callbacks directly. Time is
virtual, so the settle watchdog, timeouts and metrics durations run deterministically.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from collections import defaultdict
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from deepslate.core import DeepslateSession, HostedTtsConfig, TriggerMode

from livekit import rtc
from livekit.agents import NOT_GIVEN, llm
from livekit.agents.llm import FunctionCall, GenerationCreatedEvent, MessageGeneration
from livekit.agents.llm.chat_context import Instructions
from livekit.agents.metrics import RealtimeModelMetrics
from livekit.plugins.deepslate import RealtimeModel
from livekit.plugins.deepslate.realtime import realtime_model as _realtime_model

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

LABEL = "livekit.plugins.deepslate.realtime.realtime_model.RealtimeModel"
EPOCH = 1_700_000_000.0
SAMPLE_RATE = 24000
BYTES_PER_SECOND = SAMPLE_RATE * 2

OUTBOUND = (
    "send_audio",
    "send_text",
    "send_direct_speech",
    "send_conversation_query",
    "send_tool_response",
    "update_tools",
    "reconfigure",
    "trigger_inference",
    "export_chat_history",
)


def pcm(seconds: float) -> bytes:
    return b"\x00" * round(seconds * BYTES_PER_SECOND)


def snapshot(turn_id: int | None, status: str = "DELIVERY_COMPLETE") -> dict[str, Any]:
    return {
        "role": "assistant",
        "delivery_status": status,
        "ephemeral": False,
        "content": [],
        "turn_id": turn_id,
        "truncated_at_response_turn_id": None,
    }


async def tick() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


def now() -> float:
    return asyncio.get_running_loop().time()


@dataclass
class Generation:
    """A generation as livekit-agents sees it."""

    event: GenerationCreatedEvent
    message: MessageGeneration

    @property
    def settled(self) -> bool:
        return (
            self.event.message_stream.closed
            and self.event.function_stream.closed
            and self.message.text_stream.closed
            and self.message.audio_stream.closed
        )

    async def text_chunks(self) -> list[str]:
        assert self.message.text_stream.closed
        return [chunk async for chunk in self.message.text_stream]

    async def text(self) -> str:
        return "".join(await self.text_chunks())

    async def frames(self) -> list[rtc.AudioFrame]:
        assert self.message.audio_stream.closed
        return [frame async for frame in self.message.audio_stream]

    def calls(self) -> list[FunctionCall]:
        calls = []
        while not self.event.function_stream.empty():
            calls.append(self.event.function_stream.recv_nowait())
        return calls


class Harness:
    """An offline session with its recorded outbound calls and emitted events."""

    def __init__(self, model: RealtimeModel, monkeypatch: pytest.MonkeyPatch) -> None:
        self.model = model
        self.session = model.session()
        self.sent: list[tuple[str, dict[str, Any]]] = []
        self.events: dict[str, list[Any]] = defaultdict(list)
        self.generations: list[Generation] = []
        self.exported_history: list[dict[str, Any]] = []
        self.closed = False

        core = self.session._session
        for name in OUTBOUND:
            monkeypatch.setattr(core, name, self._recorder(name))
        monkeypatch.setattr(core, "initialize", self._noop)

        for event in (
            "generation_created",
            "metrics_collected",
            "error",
            "input_speech_started",
            "input_speech_stopped",
            "input_audio_transcription_completed",
            "session_reconnected",
            "deepslate_server_event_received",
        ):
            self.session.on(event, self.events[event].append)
        self.session.on("generation_created", self._on_generation)

    def _recorder(self, name: str) -> Any:
        signature = inspect.signature(getattr(DeepslateSession, name))

        async def record(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind(None, *args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            del arguments["self"]
            self.sent.append((name, arguments))
            if name == "export_chat_history":
                return self.exported_history
            return None

        return record

    async def _noop(self, *args: Any, **kwargs: Any) -> None:
        pass

    def _on_generation(self, ev: GenerationCreatedEvent) -> None:
        self.generations.append(Generation(ev, ev.message_stream.recv_nowait()))

    def server_events(self, type: str) -> list[Any]:
        return [ev for ev in self.events["deepslate_server_event_received"] if ev.type == type]

    def sent_named(self, name: str) -> list[dict[str, Any]]:
        return [args for sent_name, args in self.sent if sent_name == name]

    def tool_responses(self) -> list[tuple[str, Any]]:
        return [(a["call_id"], a["result"]) for a in self.sent_named("send_tool_response")]

    def generation_metrics(self) -> list[RealtimeModelMetrics]:
        return [m for m in self.events["metrics_collected"] if m.request_id]

    def duration_metrics(self) -> list[RealtimeModelMetrics]:
        return [m for m in self.events["metrics_collected"] if m.session_duration]

    def acquire_metrics(self) -> list[RealtimeModelMetrics]:
        return [m for m in self.events["metrics_collected"] if m.acquire_time]

    async def aclose(self) -> None:
        self.closed = True
        await self.session.aclose()

    async def speak(self, turn_id: int, text: str, seconds: float) -> None:
        """Starts a model turn with its text and audio, without playback progress."""
        await self.session.on_response_begin(turn_id)
        await self.session.on_text_fragment(text, turn_id)
        await self.session.on_audio_chunk(pcm(seconds), SAMPLE_RATE, 1, None, turn_id)

    async def barge_in(self) -> None:
        await self.session.on_vad_state_event("SILENCE", "SPEECH_STARTING", 0, 1)
        await self.session.on_vad_state_event("SPEECH_STARTING", "SPEECH", 0, 2)


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DeepslateSession, "start", lambda self: None)
    for var in ("DEEPSLATE_VENDOR_ID", "DEEPSLATE_ORGANIZATION_ID", "DEEPSLATE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("DEEPSLATE_MODEL", raising=False)


@pytest.fixture(autouse=True)
def _clock(monkeypatch: pytest.MonkeyPatch) -> None:
    # Both clocks of the plugin follow the virtual loop, so durations are exact.
    clock = SimpleNamespace(time=lambda: EPOCH + now(), monotonic=now)
    monkeypatch.setattr(_realtime_model, "time", clock)


@pytest.fixture
async def connect(monkeypatch: pytest.MonkeyPatch) -> Any:
    harnesses: list[Harness] = []

    def factory(*, audio: bool = True, **kwargs: Any) -> Harness:
        model = RealtimeModel(
            vendor_id="v",
            organization_id="o",
            api_key="k",
            tts_config=HostedTtsConfig(voice_id="voice") if audio else NOT_GIVEN,
            **kwargs,
        )
        harness = Harness(model, monkeypatch)
        harnesses.append(harness)
        return harness

    yield factory

    for harness in harnesses:
        if not harness.closed:
            await harness.aclose()


def test_model_requires_credentials() -> None:
    with pytest.raises(ValueError, match="vendor ID"):
        RealtimeModel(organization_id="o", api_key="k")
    with pytest.raises(ValueError, match="organization ID"):
        RealtimeModel(vendor_id="v", api_key="k")
    with pytest.raises(ValueError, match="API key"):
        RealtimeModel(vendor_id="v", organization_id="o")


def test_model_capabilities_follow_tts_config() -> None:
    text_only = RealtimeModel(vendor_id="v", organization_id="o", api_key="k")
    audio = RealtimeModel(
        vendor_id="v", organization_id="o", api_key="k", tts_config=HostedTtsConfig("voice")
    )

    assert text_only.capabilities.audio_output is False
    assert audio.capabilities.audio_output is True
    caps = audio.capabilities
    assert caps.auto_tool_reply_generation is True
    assert caps.supports_say is True
    assert caps.message_truncation is False
    assert caps.turn_detection is True
    assert caps.user_transcription is True
    assert caps.manual_function_calls is False
    assert caps.per_response_tool_choice is False
    assert caps.mutable_instructions is True
    assert caps.mutable_tools is True
    assert caps.mutable_chat_context is False
    assert audio.provider == "deepslate"
    assert audio.model == "opal"
    assert audio.label == LABEL


async def test_audio_turn_settles_on_final_snapshot_after_full_playback(connect) -> None:
    h = connect()
    s = h.session
    await s.on_response_begin(1)
    await s.on_text_fragment("Hello there.", 1)
    await s.on_audio_chunk(pcm(0.1), SAMPLE_RATE, 1, None, 1)
    await s.on_audio_chunk(pcm(0.1), SAMPLE_RATE, 1, None, 1)
    await s.on_model_speech_progress(1, "Hello ", len(pcm(0.1)), True)
    await s.on_model_speech_progress(1, "there.", len(pcm(0.2)), True)
    await s.on_inference_complete(1)

    [gen] = h.generations
    assert gen.event.user_initiated is False
    assert gen.event.response_id == gen.message.message_id
    assert await gen.message.modalities == ["audio"]
    assert not gen.settled

    await s.on_turn_snapshot(snapshot(1), is_final=True)

    assert gen.settled
    chunks = await gen.text_chunks()
    assert chunks == ["Hello ", "there."]
    assert [(c.start_time, c.end_time) for c in chunks] == [(0.0, 0.1), (0.1, 0.2)]
    frames = await gen.frames()
    assert [(f.sample_rate, f.num_channels, f.samples_per_channel) for f in frames] == [
        (SAMPLE_RATE, 1, 2400),
        (SAMPLE_RATE, 1, 2400),
    ]
    assert [m.cancelled for m in h.generation_metrics()] == [False]


async def test_progress_that_goes_backward_keeps_the_new_position(connect) -> None:
    h = connect()
    s = h.session
    await s.on_response_begin(1)
    await s.on_text_fragment("One two three.", 1)
    await s.on_audio_chunk(pcm(0.3), SAMPLE_RATE, 1, None, 1)
    await s.on_model_speech_progress(1, "One ", len(pcm(0.2)), True)
    await s.on_model_speech_progress(1, "two ", len(pcm(0.1)), True)
    await s.on_model_speech_progress(1, "three.", len(pcm(0.3)), True)
    await s.on_turn_snapshot(snapshot(1), is_final=True)

    [gen] = h.generations
    assert gen.settled
    chunks = await gen.text_chunks()
    assert [(c.start_time, c.end_time) for c in chunks] == [(0.0, 0.2), (0.1, 0.1), (0.1, 0.3)]


async def test_non_final_snapshot_and_inference_complete_do_not_settle(connect) -> None:
    h = connect()
    s = h.session
    await h.speak(1, "Hi.", 0.1)
    await s.on_model_speech_progress(1, "Hi.", len(pcm(0.1)), True)
    await s.on_inference_complete(1)
    await s.on_turn_snapshot(snapshot(1, "DELIVERY_IN_PROGRESS"), is_final=False)

    assert not h.generations[0].settled


@pytest.mark.parametrize("end", ["response_end", "final_snapshot"])
async def test_ended_turn_waits_for_playback_to_catch_up(connect, end: str) -> None:
    h = connect()
    s = h.session
    await h.speak(1, "Hello there.", 0.2)
    if end == "response_end":
        await s.on_response_end(1)
    else:
        await s.on_turn_snapshot(snapshot(1), is_final=True)
    [gen] = h.generations

    await s.on_model_speech_progress(1, "Hello ", len(pcm(0.1)), True)
    assert not gen.settled

    await s.on_model_speech_progress(1, "there.", len(pcm(0.2)), True)
    assert gen.settled
    assert await gen.text() == "Hello there."
    assert [m.cancelled for m in h.generation_metrics()] == [False]


async def test_final_snapshot_settles_once_all_text_is_spoken(connect) -> None:
    h = connect()
    s = h.session
    await h.speak(1, "Hello there.", 0.2)
    await s.on_model_speech_progress(1, "Hello there.", len(pcm(0.1)), True)
    [gen] = h.generations
    assert not gen.settled

    await s.on_turn_snapshot(snapshot(1), is_final=True)

    assert gen.settled


async def test_interrupted_final_snapshot_cancels_the_turn(connect) -> None:
    h = connect()
    s = h.session
    await h.speak(1, "Hello there.", 0.2)

    await s.on_turn_snapshot(snapshot(1, "DELIVERY_INTERRUPTED"), is_final=True)

    assert h.generations[0].settled
    assert [m.cancelled for m in h.generation_metrics()] == [True]


async def test_watchdog_settles_stalled_playback_after_unplayed_audio_and_grace(
    connect,
) -> None:
    h = connect()
    s = h.session
    await h.speak(1, "Hello there.", 1.0)
    await s.on_model_speech_progress(1, "Hello ", len(pcm(0.25)), True)
    start = now()
    await s.on_response_end(1)
    [gen] = h.generations

    # 0.75 s of unplayed audio plus the 0.5 s grace period
    await asyncio.sleep(1.2)
    assert not gen.settled
    await asyncio.sleep(0.1)
    assert gen.settled
    assert now() - start == pytest.approx(1.3, abs=1e-3)

    assert await gen.text() == "Hello "
    assert [m.cancelled for m in h.generation_metrics()] == [False]


async def test_watchdog_waits_again_while_playback_advances(connect) -> None:
    h = connect()
    s = h.session
    await h.speak(1, "Hello there.", 1.0)
    await s.on_response_end(1)
    [gen] = h.generations

    # first deadline after 1.0 s unplayed + 0.5 s grace
    await asyncio.sleep(1.0)
    await s.on_model_speech_progress(1, "Hello ", len(pcm(0.5)), True)
    await asyncio.sleep(0.6)
    assert not gen.settled

    # rescheduled for 0.5 s unplayed + 0.5 s grace after the first deadline
    await asyncio.sleep(0.8)
    assert not gen.settled
    await asyncio.sleep(0.2)
    assert gen.settled
    assert await gen.text() == "Hello "


async def test_text_only_turn_settles_on_response_end(connect) -> None:
    h = connect(audio=False)
    s = h.session
    await s.on_response_begin(1)
    await s.on_text_fragment("Hello ", 1)
    await s.on_text_fragment("there.", 1)
    [gen] = h.generations
    assert await gen.message.modalities == ["text"]
    assert gen.message.audio_stream.closed
    assert not gen.settled

    await s.on_response_end(1)

    assert gen.settled
    assert await gen.text_chunks() == ["Hello ", "there."]
    assert await gen.frames() == []


async def test_settled_turn_without_text_ends_its_text_stream_with_empty_chunk(connect) -> None:
    h = connect()
    await h.session.on_response_begin(1)

    h.session.interrupt()

    assert await h.generations[0].text_chunks() == [""]


async def test_vad_barge_in_cancels_open_generation(connect) -> None:
    h = connect()
    s = h.session
    await h.speak(1, "Hello there.", 0.5)
    [gen] = h.generations

    await s.on_vad_state_event("SILENCE", "SPEECH_STARTING", 0, 1)
    assert not gen.settled
    assert h.events["input_speech_started"] == []

    await s.on_vad_state_event("SPEECH_STARTING", "SPEECH", 0, 2)
    assert gen.settled
    assert len(h.events["input_speech_started"]) == 1
    assert [m.cancelled for m in h.generation_metrics()] == [True]


async def test_vad_barge_in_does_not_cancel_uninterruptable_direct_speech(connect) -> None:
    h = connect()
    s = h.session
    await s.speak_direct("Please hold.", include_in_history=False, uninterruptable=True)
    assert h.sent_named("send_direct_speech") == [
        {"text": "Please hold.", "include_in_history": False, "uninterruptable": True}
    ]
    await h.speak(1, "Please hold.", 0.5)
    [gen] = h.generations

    await h.barge_in()

    assert not gen.settled
    assert h.events["input_speech_started"] == []
    assert h.generation_metrics() == []


async def test_uninterruptable_flag_applies_only_to_the_next_generation(connect) -> None:
    h = connect()
    s = h.session
    await s.speak_direct("Please hold.", uninterruptable=True)
    await h.speak(1, "Please hold.", 0.5)
    await s.on_response_end(1)
    await s.on_model_speech_progress(1, "Please hold.", len(pcm(0.5)), True)
    await h.speak(2, "Next.", 0.5)

    await h.barge_in()

    assert h.generations[1].settled
    assert len(h.events["input_speech_started"]) == 1


async def test_speech_end_emits_input_speech_stopped(connect) -> None:
    h = connect()
    s = h.session
    await s.on_vad_state_event("SPEECH", "SPEECH_ENDING", 0, 3)
    assert h.events["input_speech_stopped"] == []

    await s.on_vad_state_event("SPEECH_ENDING", "SILENCE", 0, 4)

    [ev] = h.events["input_speech_stopped"]
    assert ev.user_transcription_enabled is True


async def test_user_transcription_carries_speech_start_time(connect) -> None:
    h = connect()
    s = h.session
    await asyncio.sleep(3.0)
    started = EPOCH + now()
    await s.on_vad_state_event("SILENCE", "SPEECH_STARTING", 0, 1)
    await asyncio.sleep(0.2)
    await s.on_vad_state_event("SPEECH_STARTING", "SPEECH", 0, 2)
    await s.on_user_transcription("hallo", "de", 0)
    await s.on_user_transcription("noch was", "de", 2)

    first, second = h.events["input_audio_transcription_completed"]
    assert (first.transcript, first.is_final) == ("hallo", True)
    assert first.turn_started_at == pytest.approx(started)
    assert second.turn_started_at is None


async def test_interrupt_cancels_open_generations(connect) -> None:
    h = connect()
    await h.speak(1, "One.", 0.5)
    await h.speak(2, "Two.", 0.5)

    h.session.interrupt()

    assert all(gen.settled for gen in h.generations)
    assert [m.cancelled for m in h.generation_metrics()] == [True, True]


def tool_output_ctx(*outputs: tuple[str, str]) -> llm.ChatContext:
    ctx = llm.ChatContext.empty()
    for call_id, output in outputs:
        ctx.insert(llm.FunctionCallOutput(call_id=call_id, output=output, is_error=False))
    return ctx


async def test_tool_call_is_delivered_and_its_output_sent_once(connect) -> None:
    h = connect()
    s = h.session
    await s.on_response_begin(1)
    await s.on_tool_call("call_1", "get_weather", {"city": "Berlin"}, 1)

    [gen] = h.generations
    [call] = gen.calls()
    assert (call.call_id, call.name, json.loads(call.arguments)) == (
        "call_1",
        "get_weather",
        {"city": "Berlin"},
    )
    assert not gen.settled

    ctx = tool_output_ctx(("call_1", "sunny"))
    await s.update_chat_ctx(ctx)
    await s.update_chat_ctx(ctx)

    assert h.tool_responses() == [("call_1", "sunny")]


async def test_tool_output_for_unknown_or_answered_call_is_not_sent(connect) -> None:
    h = connect()
    s = h.session
    await s.on_response_begin(1)
    await s.on_tool_call("call_1", "get_weather", {}, 1)
    await s.update_chat_ctx(tool_output_ctx(("call_1", "sunny")))

    await s.update_chat_ctx(tool_output_ctx(("call_1", "rainy"), ("call_unknown", "x")))

    assert h.tool_responses() == [("call_1", "sunny")]


async def test_tool_output_after_barge_in_is_sent(connect) -> None:
    h = connect()
    s = h.session
    await s.on_response_begin(1)
    await s.on_tool_call("call_1", "get_weather", {}, 1)

    await h.barge_in()
    await tick()

    assert h.tool_responses() == []

    await s.update_chat_ctx(tool_output_ctx(("call_1", "sunny")))

    assert h.tool_responses() == [("call_1", "sunny")]


async def test_tool_call_for_settled_turn_runs_on_reopened_generation(connect) -> None:
    h = connect(audio=False)
    s = h.session
    await s.on_response_begin(1)
    await s.on_response_end(1)
    assert h.generations[0].settled

    await s.on_tool_call("call_1", "get_weather", {}, 1)

    first, reopened = h.generations
    assert reopened.event.user_initiated is False
    assert reopened.event.response_id != first.event.response_id
    assert [c.call_id for c in reopened.calls()] == ["call_1"]
    assert reopened.settled
    assert [m.cancelled for m in h.generation_metrics()] == [False, False]

    await s.update_chat_ctx(tool_output_ctx(("call_1", "sunny")))

    assert h.tool_responses() == [("call_1", "sunny")]


async def test_reopened_generation_leaves_the_waiting_request_to_the_next_reply(connect) -> None:
    h = connect(audio=False)
    s = h.session
    await s.on_response_begin(1)
    await s.on_response_end(1)
    await s.speak_direct("Please hold.", uninterruptable=True)
    fut = s.say("Please hold.")
    await tick()

    await s.on_tool_call("call_1", "get_weather", {}, 1)
    await tick()

    assert not fut.done()
    await s.on_response_begin(2)
    ev = await fut
    assert ev is h.generations[2].event
    await h.barge_in()
    assert not h.generations[2].settled


async def test_late_output_for_settled_turn_is_dropped(connect) -> None:
    h = connect()
    s = h.session
    await h.speak(1, "Hi.", 0.1)
    h.session.interrupt()

    await s.on_text_fragment("late", 1)
    await s.on_audio_chunk(pcm(0.1), SAMPLE_RATE, 1, None, 1)
    await s.on_model_speech_progress(1, "late", len(pcm(0.1)), True)
    await s.on_response_end(1)

    assert len(h.generations) == 1
    assert len(h.generation_metrics()) == 1


async def test_missing_turn_id_falls_back_to_the_last_turn(connect) -> None:
    h = connect()
    s = h.session
    await s.on_response_begin(4)
    await s.on_response_begin(5)

    await s.on_text_fragment("Hi.", None)
    await s.on_audio_chunk(pcm(0.1), SAMPLE_RATE, 1, None, None)
    await s.on_tool_call("call_1", "get_weather", {}, None)

    assert len(h.generations) == 2
    await s.on_model_speech_progress(5, "Hi.", len(pcm(0.1)), True)
    await s.on_response_end(5)
    latest = h.generations[1]
    assert latest.settled
    assert await latest.text() == "Hi."
    assert len(await latest.frames()) == 1
    assert [c.call_id for c in latest.calls()] == ["call_1"]


async def test_generate_reply_resolves_with_next_generation(connect) -> None:
    h = connect()
    s = h.session
    fut = s.generate_reply()
    await tick()

    await s.on_response_begin(1)

    ev = await fut
    assert ev.user_initiated is True
    assert ev is h.generations[0].event


async def test_requests_resolve_in_fifo_order(connect) -> None:
    h = connect()
    s = h.session
    first, second = s.generate_reply(), s.say("Hi")
    await tick()

    await s.on_response_begin(1)
    await tick()
    assert first.done()
    assert not second.done()
    await s.on_response_begin(2)

    assert (await first).response_id == h.generations[0].event.response_id
    assert (await second).response_id == h.generations[1].event.response_id
    assert all(g.event.user_initiated for g in h.generations)


async def test_server_initiated_generation_is_not_user_initiated(connect) -> None:
    h = connect()
    await h.session.on_response_begin(1)

    assert h.generations[0].event.user_initiated is False


@pytest.mark.parametrize("operation", ["generate_reply", "say"])
async def test_request_times_out_with_realtime_error(connect, operation: str) -> None:
    h = connect(generate_reply_timeout=5.0)
    s = h.session
    start = now()
    fut = s.generate_reply() if operation == "generate_reply" else s.say("Hi")

    with pytest.raises(llm.RealtimeError, match=f"{operation} timed out after 5.0s"):
        await fut
    assert now() - start == pytest.approx(5.0, abs=1e-3)

    await s.on_response_begin(1)
    assert h.generations[0].event.user_initiated is False


async def test_cancelled_request_does_not_claim_the_next_generation(connect) -> None:
    h = connect()
    s = h.session
    fut = s.generate_reply()
    await tick()
    fut.cancel()
    await tick()

    await s.on_response_begin(1)

    assert fut.cancelled()
    assert h.generations[0].event.user_initiated is False


async def test_request_that_fails_to_send_claims_no_generation(connect, monkeypatch) -> None:
    h = connect()
    s = h.session

    async def fail(*args: Any, **kwargs: Any) -> None:
        raise ConnectionError("send failed")

    monkeypatch.setattr(s._session, "send_direct_speech", fail)
    with pytest.raises(ConnectionError):
        await s.say("lost")

    await s.on_response_begin(1)
    assert h.generations[0].event.user_initiated is False


async def test_generate_reply_without_pending_text_triggers_inference(connect) -> None:
    h = connect()
    s = h.session
    s.generate_reply()
    s.generate_reply(instructions="Be brief.")
    await tick()

    assert h.sent_named("trigger_inference") == [
        {"instructions": None, "flush_vad": False},
        {"instructions": "Be brief.", "flush_vad": False},
    ]
    assert h.sent_named("send_text") == []
    s.interrupt()
    await s.on_response_begin(1)
    await s.on_response_begin(2)


async def test_generate_reply_sends_pending_user_text_with_immediate_trigger(connect) -> None:
    h = connect()
    s = h.session
    await s.update_chat_ctx(llm.ChatContext.empty())
    ctx = llm.ChatContext.empty()
    ctx.add_message(role="user", content="What time is it?")
    await s.update_chat_ctx(ctx)

    s.generate_reply()
    await tick()
    s.generate_reply()
    await tick()

    assert h.sent_named("send_text") == [
        {"text": "What time is it?", "trigger": TriggerMode.IMMEDIATE},
    ]
    assert h.sent_named("trigger_inference") == [{"instructions": None, "flush_vad": False}]
    await s.on_response_begin(1)
    await s.on_response_begin(2)


async def test_generate_reply_with_instructions_sends_pending_text_then_triggers(
    connect, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = connect()
    s = h.session
    order: list[str] = []

    async def initialize() -> None:
        order.append("initialize")

    monkeypatch.setattr(s._session, "initialize", initialize)
    await s.update_chat_ctx(llm.ChatContext.empty())
    ctx = llm.ChatContext.empty()
    ctx.add_message(role="user", content="What time is it?")
    await s.update_chat_ctx(ctx)

    s.generate_reply(instructions="Answer in German.")
    await tick()

    assert order == ["initialize"]
    assert [name for name, _ in h.sent] == ["send_text", "trigger_inference"]
    assert h.sent_named("send_text") == [
        {"text": "What time is it?", "trigger": TriggerMode.NO_TRIGGER},
    ]
    assert h.sent_named("trigger_inference") == [
        {"instructions": "Answer in German.", "flush_vad": False}
    ]
    await s.on_response_begin(1)


async def test_history_from_session_start_is_not_resent_as_user_text(connect) -> None:
    h = connect()
    s = h.session
    history = llm.ChatContext.empty()
    history.add_message(role="user", content="Please transfer me to the weather desk.")
    history.add_message(role="assistant", content="Transferring you now.")
    await s.update_chat_ctx(history)

    s.generate_reply()
    await tick()

    assert h.sent_named("send_text") == []
    assert h.sent_named("trigger_inference") == [{"instructions": None, "flush_vad": False}]
    await s.on_response_begin(1)


async def test_starting_history_logs_that_it_is_not_loaded(connect, caplog) -> None:
    h = connect()
    history = llm.ChatContext.empty()
    history.add_message(role="user", content="Please transfer me to the weather desk.")

    with caplog.at_level("WARNING", logger=_realtime_model.logger.name):
        await h.session.update_chat_ctx(llm.ChatContext.empty())
        assert caplog.records == []
        await h.session.update_chat_ctx(history)
    assert caplog.records == []

    h2 = connect()
    with caplog.at_level("WARNING", logger=_realtime_model.logger.name):
        await h2.session.update_chat_ctx(history)
    assert [r.getMessage() for r in caplog.records] == [
        "Deepslate cannot load existing chat history, the session starts without it"
    ]


async def test_spoken_user_turn_is_not_resent_as_user_text(connect) -> None:
    h = connect()
    s = h.session
    await s.update_chat_ctx(llm.ChatContext.empty())
    await s.on_user_transcription("What time is it?", "en", 0)
    [ev] = h.events["input_audio_transcription_completed"]
    agent_ctx = llm.ChatContext.empty()
    agent_ctx.add_message(role="user", content=ev.transcript, id=ev.item_id)
    await s.update_chat_ctx(agent_ctx)

    s.generate_reply()
    await tick()

    assert h.sent_named("send_text") == []
    assert h.sent_named("trigger_inference") == [{"instructions": None, "flush_vad": False}]
    await s.on_response_begin(1)


async def test_new_user_messages_are_all_sent_in_order(connect) -> None:
    h = connect()
    s = h.session
    await s.update_chat_ctx(llm.ChatContext.empty())
    ctx = llm.ChatContext.empty()
    ctx.add_message(role="user", content="My order number is 42.")
    ctx.add_message(role="user", content="Where is it?")
    await s.update_chat_ctx(ctx)

    s.generate_reply()
    await tick()

    assert h.sent_named("send_text") == [
        {"text": "My order number is 42.", "trigger": TriggerMode.NO_TRIGGER},
        {"text": "Where is it?", "trigger": TriggerMode.IMMEDIATE},
    ]
    await s.on_response_begin(1)


@pytest.mark.parametrize("change", ["replaced", "edited"])
async def test_unsent_user_message_follows_the_latest_context(connect, change: str) -> None:
    h = connect()
    s = h.session
    await s.update_chat_ctx(llm.ChatContext.empty())
    ctx = llm.ChatContext.empty()
    staged = ctx.add_message(role="user", content="My order number is 42.")
    await s.update_chat_ctx(ctx)

    ctx = llm.ChatContext.empty()
    if change == "replaced":
        ctx.add_message(role="user", content="My order number is 24.")
    else:
        ctx.add_message(role="user", content="My order number is 24.", id=staged.id)
    await s.update_chat_ctx(ctx)
    s.generate_reply()
    await tick()

    assert h.sent_named("send_text") == [
        {"text": "My order number is 24.", "trigger": TriggerMode.IMMEDIATE},
    ]
    await s.on_response_begin(1)


async def test_say_sends_direct_speech_and_joins_streamed_text(connect) -> None:
    h = connect()
    s = h.session

    async def chunks() -> Any:
        for part in ("Hel", "lo ", "there"):
            yield part

    fut = s.say(chunks())
    await tick()
    await s.on_response_begin(1)
    await fut

    assert h.sent_named("send_direct_speech") == [
        {"text": "Hello there", "include_in_history": True, "uninterruptable": False}
    ]


async def test_send_text_forwards_trigger_mode(connect) -> None:
    h = connect()
    await h.session.send_text("hello")
    await h.session.send_text("now", TriggerMode.IMMEDIATE)

    assert h.sent_named("send_text") == [
        {"text": "hello", "trigger": TriggerMode.NO_TRIGGER},
        {"text": "now", "trigger": TriggerMode.IMMEDIATE},
    ]


async def test_query_conversation_resolves_with_matching_result(connect) -> None:
    h = connect()
    s = h.session
    task = asyncio.create_task(s.query_conversation("Summarize.", "Be brief."))
    await tick()

    [query] = h.sent_named("send_conversation_query")
    assert (query["prompt"], query["instructions"]) == ("Summarize.", "Be brief.")
    await s.on_conversation_query_result("query_other", "ignored")
    assert not task.done()

    await s.on_conversation_query_result(query["query_id"], "A summary.")

    assert await task == "A summary."


async def test_pending_query_fails_when_the_session_closes(connect) -> None:
    h = connect()
    s = h.session
    task = asyncio.create_task(s.query_conversation("Summarize."))
    await tick()

    await s.aclose()

    with pytest.raises(llm.RealtimeError):
        await task


async def test_pending_query_fails_on_reconnect_after_the_session_was_ready(connect) -> None:
    h = connect()
    s = h.session
    await s.on_session_initialized()
    task = asyncio.create_task(s.query_conversation("Summarize."))
    await tick()

    await s.on_connecting()

    with pytest.raises(llm.RealtimeError):
        await task


async def test_pending_query_survives_the_first_connect(connect) -> None:
    h = connect()
    s = h.session
    task = asyncio.create_task(s.query_conversation("Summarize."))
    await tick()

    await s.on_connecting()
    [query] = h.sent_named("send_conversation_query")
    await s.on_conversation_query_result(query["query_id"], "A summary.")

    assert await task == "A summary."


@pytest.mark.parametrize("operation", ["generate_reply", "say"])
@pytest.mark.parametrize("ending", ["close", "reconnect"])
async def test_pending_request_fails_when_the_session_ends(
    connect, operation: str, ending: str
) -> None:
    h = connect(generate_reply_timeout=0)
    s = h.session
    await s.on_session_initialized()
    fut = s.generate_reply() if operation == "generate_reply" else s.say("Hi")
    await tick()

    if ending == "close":
        await h.aclose()
    else:
        await s.on_connecting()

    with pytest.raises(llm.RealtimeError):
        await fut


async def test_pending_request_survives_the_first_connect(connect) -> None:
    h = connect()
    s = h.session
    fut = s.generate_reply()
    await tick()

    await s.on_connecting()
    await s.on_response_begin(1)

    assert (await fut) is h.generations[0].event


async def test_sessions_of_one_model_keep_their_own_instructions() -> None:
    model = RealtimeModel(vendor_id="v", organization_id="o", api_key="k")
    first, second = model.session(), model.session()

    await first.update_instructions("You are agent A.")

    assert first._session._options.system_prompt == "You are agent A."
    assert second._session._options.system_prompt == "You are a helpful assistant."
    third = model.session()
    assert third._session._options.system_prompt == "You are a helpful assistant."
    for session in (first, second, third):
        await session.aclose()


async def test_model_options_reach_its_live_sessions() -> None:
    model = RealtimeModel(vendor_id="v", organization_id="o", api_key="k")
    session = model.session()

    model.update_options(system_prompt="Be terse.", temperature=0.7)

    assert session._session._options.system_prompt == "Be terse."
    assert session._session._options.temperature == 0.7
    await session.aclose()


async def test_export_chat_history_returns_core_result(connect) -> None:
    h = connect()
    h.exported_history = [snapshot(1)]

    result = await h.session.export_chat_history(await_pending=True, exclude_audio=True)

    assert result == [snapshot(1)]
    assert h.sent_named("export_chat_history") == [{"await_pending": True, "exclude_audio": True}]


async def test_chat_history_event_is_emitted(connect) -> None:
    h = connect()
    await h.session.on_chat_history([snapshot(1)])

    [ev] = h.server_events("chat_history")
    assert ev.messages == [snapshot(1)]


async def test_server_error_is_emitted_as_unrecoverable(connect) -> None:
    h = connect()
    await h.session.on_error("ERROR_INFERENCE", "boom", "trace-1")
    await h.session.on_error("ERROR_INFERENCE", "again", None)

    first, second = h.events["error"]
    assert first.label == LABEL
    assert first.recoverable is False
    assert isinstance(first.error, RuntimeError)
    assert str(first.error) == "[Deepslate] ERROR_INFERENCE: boom (trace_id=trace-1)"
    assert str(second.error) == "[Deepslate] ERROR_INFERENCE: again"


async def test_fatal_error_is_emitted_as_unrecoverable(connect) -> None:
    h = connect()
    error = ConnectionError("gone")

    await h.session.on_fatal_error(error)

    [ev] = h.events["error"]
    assert ev.error is error
    assert ev.recoverable is False
    assert ev.label == LABEL


async def test_reconnect_cancels_generations_and_forgets_tool_calls(connect) -> None:
    h = connect()
    s = h.session
    await s.on_response_begin(1)
    await s.on_tool_call("call_1", "get_weather", {}, 1)

    await s.on_connecting()
    await tick()

    [gen] = h.generations
    assert gen.settled
    assert [m.cancelled for m in h.generation_metrics()] == [True]
    assert h.tool_responses() == []
    await s.update_chat_ctx(tool_output_ctx(("call_1", "sunny")))
    assert h.tool_responses() == []
    assert h.events["session_reconnected"] == []


async def test_reconnect_lets_turn_ids_start_over(connect) -> None:
    h = connect(audio=False)
    s = h.session
    await s.on_response_begin(1)
    await s.on_response_end(1)

    await s.on_connecting()
    await s.on_response_begin(1)
    await s.on_text_fragment("Hi.", 1)

    assert len(h.generations) == 2
    assert not h.generations[1].settled


async def test_session_initialized_reports_connection_acquire_time(connect) -> None:
    h = connect()
    s = h.session
    await asyncio.sleep(1.5)
    await s.on_session_initialized()
    await asyncio.sleep(10.0)
    await s.on_connecting()
    await asyncio.sleep(2.0)
    await s.on_session_initialized()

    first, second = h.acquire_metrics()
    assert first.acquire_time == pytest.approx(1.5, abs=1e-3)
    assert second.acquire_time == pytest.approx(2.0, abs=1e-3)
    assert (first.label, first.request_id) == (LABEL, "")
    assert first.metadata.model_name == "opal"
    assert first.metadata.model_provider == "deepslate"
    assert len(h.server_events("session_initialized")) == 2


async def test_generation_metrics_report_timing_and_audio(connect) -> None:
    h = connect()
    s = h.session
    await s.on_response_begin(1)
    created = EPOCH + now()
    await asyncio.sleep(0.3)
    await s.on_audio_chunk(pcm(0.5), SAMPLE_RATE, 1, None, 1)
    await asyncio.sleep(0.2)
    await s.on_model_speech_progress(1, "", len(pcm(0.5)), True)
    await s.on_response_end(1)

    [metrics] = h.generation_metrics()
    assert metrics.label == LABEL
    assert metrics.request_id == h.generations[0].event.response_id
    assert metrics.timestamp == pytest.approx(created)
    assert metrics.ttft == pytest.approx(0.3, abs=1e-3)
    assert metrics.duration == pytest.approx(0.5, abs=1e-3)
    assert metrics.cancelled is False
    assert metrics.output_token_details.audio_tokens == 0
    assert metrics.metadata.model_name == "opal"


async def test_generation_metrics_without_output_report_no_ttft(connect) -> None:
    h = connect()
    await h.session.on_response_begin(1)

    h.session.interrupt()

    [metrics] = h.generation_metrics()
    assert metrics.ttft == -1.0
    assert metrics.cancelled is True


async def test_session_duration_is_reported_once_on_close(connect) -> None:
    h = connect()
    await asyncio.sleep(45.0)

    await h.aclose()

    assert [m.session_duration for m in h.duration_metrics()] == pytest.approx([45.0], abs=1e-3)
    assert all(m.label == LABEL and m.request_id == "" for m in h.duration_metrics())


async def test_update_instructions_reconfigures_system_prompt(connect) -> None:
    h = connect()
    await h.session.update_instructions("Be nice.")

    assert h.sent_named("reconfigure") == [{"system_prompt": "Be nice.", "temperature": None}]


@pytest.mark.parametrize(
    ("audio", "expected"), [(True, "Base.\n\nSpoken."), (False, "Base.\n\nWritten.")]
)
async def test_update_instructions_renders_for_output_modality(
    connect, audio: bool, expected: str
) -> None:
    h = connect(audio=audio)
    await h.session.update_instructions(Instructions("Base.", audio="Spoken.", text="Written."))

    [args] = h.sent_named("reconfigure")
    assert args["system_prompt"] == expected


@llm.function_tool
async def get_weather(city: str) -> str:
    """Look up the weather.

    Args:
        city: The city to look up.
    """
    return "sunny"


@llm.function_tool(
    raw_schema={
        "name": "hang_up",
        "description": "End the call.",
        "parameters": {"type": "object", "properties": {}},
    }
)
async def hang_up(raw_arguments: dict[str, object]) -> None:
    pass


async def test_update_tools_sends_function_definitions(connect) -> None:
    h = connect()
    await h.session.update_tools([get_weather, hang_up])

    [args] = h.sent_named("update_tools")
    weather, hangup = args["tools"]
    assert weather["type"] == "function"
    assert weather["function"]["name"] == "get_weather"
    assert weather["function"]["description"].startswith("Look up the weather.")
    assert weather["function"]["parameters"]["properties"]["city"]["type"] == "string"
    assert weather["function"]["parameters"]["required"] == ["city"]
    assert hangup == {
        "type": "function",
        "function": {
            "name": "hang_up",
            "description": "End the call.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    assert set(h.session.tools.function_tools) == {"get_weather", "hang_up"}


async def test_update_options_tool_choice_filters_sent_tools(connect) -> None:
    h = connect()
    s = h.session
    await s.update_tools([get_weather, hang_up])

    s.update_options(tool_choice="none")
    await tick()
    s.update_options(tool_choice="none")
    await tick()
    s.update_options(tool_choice={"type": "function", "function": {"name": "hang_up"}})
    await tick()
    s.update_options(tool_choice="auto")
    await tick()
    s.update_options()
    await tick()

    sent = [[t["function"]["name"] for t in args["tools"]] for args in h.sent_named("update_tools")]
    assert sent == [["get_weather", "hang_up"], [], ["hang_up"], ["get_weather", "hang_up"]]


async def test_required_tool_choice_sends_all_tools_and_warns(connect, caplog) -> None:
    h = connect()
    s = h.session
    await s.update_tools([get_weather, hang_up])

    with caplog.at_level("WARNING", logger=_realtime_model.logger.name):
        s.update_options(tool_choice="required")
        await tick()

    [_, sent] = h.sent_named("update_tools")
    assert [t["function"]["name"] for t in sent["tools"]] == ["get_weather", "hang_up"]
    assert [r.getMessage() for r in caplog.records] == [
        "tool_choice 'required' is not supported by Deepslate, using 'auto'"
    ]


async def test_push_audio_forwards_frames(connect) -> None:
    h = connect()
    frame = rtc.AudioFrame(
        data=pcm(0.01), sample_rate=SAMPLE_RATE, num_channels=1, samples_per_channel=240
    )

    h.session.push_audio(frame)
    await tick()

    assert h.sent_named("send_audio") == [
        {
            "pcm_bytes": pcm(0.01),
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "trigger": TriggerMode.IMMEDIATE,
        }
    ]


async def test_audio_keeps_flowing_after_a_failed_send(
    connect, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = connect()
    sent: list[bytes] = []

    async def send_audio(pcm_bytes: bytes, sample_rate: int, channels: int) -> None:
        if not sent:
            sent.append(b"")
            raise RuntimeError("send failed")
        sent.append(pcm_bytes)

    monkeypatch.setattr(h.session._session, "send_audio", send_audio)
    for seconds in (0.01, 0.02):
        h.session.push_audio(
            rtc.AudioFrame(
                data=pcm(seconds),
                sample_rate=SAMPLE_RATE,
                num_channels=1,
                samples_per_channel=round(SAMPLE_RATE * seconds),
            )
        )
    await tick()

    assert sent == [b"", pcm(0.02)]


async def test_aclose_cancels_open_generations_and_ignores_later_audio(connect) -> None:
    h = connect()
    s = h.session
    await s.on_response_begin(1)
    await s.on_tool_call("call_1", "get_weather", {}, 1)

    await h.aclose()
    s.push_audio(
        rtc.AudioFrame(
            data=pcm(0.01), sample_rate=SAMPLE_RATE, num_channels=1, samples_per_channel=240
        )
    )
    await tick()

    assert h.generations[0].settled
    assert [m.cancelled for m in h.generation_metrics()] == [True]
    assert h.tool_responses() == []
    assert h.sent_named("send_audio") == []


async def test_aclose_without_generations_does_not_raise(connect) -> None:
    h = connect()

    await h.aclose()

    assert h.generations == []
    assert h.session.chat_ctx.items == []
