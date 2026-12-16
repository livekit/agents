"""The session report ships ``session.options`` as a log attribute. The OTel exporter
stringifies anything that is not a primitive, so an object left in the options (the turn
detector, for one) used to reach the cloud as ``<... object at 0x...>``. These tests pin the
descriptive form the serializer produces instead."""

from __future__ import annotations

import copy
import gc
import json
import pickle
import weakref
from collections.abc import Sequence
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import BaseModel, Field, RootModel

from livekit.agents import AgentSession, inference
from livekit.agents.llm import ChatContext, ChatMessage, LLMError, ToolsetError
from livekit.agents.metrics import (
    AgentSessionUsage,
    LLMModelUsage,
    TTSModelUsage,
    VADMetrics,
)
from livekit.agents.stt import STTError
from livekit.agents.telemetry.traces import (
    _describe_option_object,
    _serialize_option_value,
    _serialize_session_options,
)
from livekit.agents.tts import TTSError
from livekit.agents.types import NOT_GIVEN
from livekit.agents.voice.events import (
    CloseEvent,
    CloseReason,
    ErrorEvent,
    MetricsCollectedEvent,
    SessionUsageUpdatedEvent,
    SpeechCreatedEvent,
)
from livekit.agents.voice.report import SessionReport, _close_reason_name
from livekit.agents.voice.speech_handle import SpeechHandle

from .fake_llm import FakeLLM

pytestmark = pytest.mark.unit


def _turn_detection(serialized: dict[str, Any]) -> Any:
    return serialized["turn_handling"]["turn_detection"]


def _assert_report_safe(value: Any) -> None:
    """Everything left after serialization must be JSON primitives, lists, or dicts."""
    json.dumps(value)  # raises on anything the exporter would have to stringify
    if isinstance(value, dict):
        for v in value.values():
            _assert_report_safe(v)
    elif isinstance(value, list):
        for v in value:
            _assert_report_safe(v)
    else:
        assert value is None or isinstance(value, (str, bool, int, float))


def test_default_turn_detector_is_described_not_reprd() -> None:
    session = AgentSession()  # eager inference.TurnDetector() default
    serialized = _serialize_session_options(session.options)

    td = _turn_detection(serialized)
    assert isinstance(td, str)
    assert "object at 0x" not in td
    assert td.startswith("livekit.agents.inference.eot.detector.TurnDetector(")
    assert "model=turn-detector-" in td
    assert "provider=livekit" in td
    assert "sample_rate=16000" in td
    assert "local_fallback=True" in td
    # server-calibrated defaults in use: the override fields must be absent, not "NOT_GIVEN"
    assert "threshold_overrides" not in td
    assert "NOT_GIVEN" not in td
    _assert_report_safe(serialized)


def test_turn_detector_threshold_overrides_are_shown() -> None:
    td = inference.TurnDetector(
        version="v1-mini",
        unlikely_threshold=0.2,
        backchannel_threshold={"en": 0.7, "fr": 0.6},
    )
    desc = _describe_option_object(td)
    assert "threshold_overrides=0.2" in desc
    # dict overrides are rendered deterministically
    assert 'backchannel_threshold_overrides={"en": 0.7, "fr": 0.6}' in desc


def test_turn_detector_description_leaks_no_credentials() -> None:
    td = inference.TurnDetector(
        version="v1",
        base_url="https://inference.example.com",
        api_key="APIsecretkey123",
        api_secret="verysecretvalue",
    )
    desc = _describe_option_object(td)
    assert "APIsecretkey123" not in desc
    assert "verysecretvalue" not in desc
    assert "inference.example.com" not in desc


def test_mode_strings_pass_through() -> None:
    session = AgentSession(turn_handling={"turn_detection": "vad"})
    assert _turn_detection(_serialize_session_options(session.options)) == "vad"

    session = AgentSession(turn_handling={"turn_detection": "manual"})
    assert _turn_detection(_serialize_session_options(session.options)) == "manual"


def test_object_implementing_describe_options_is_rendered_with_them() -> None:
    class ThirdPartyDetector:
        def describe_options(self) -> dict[str, Any]:
            return {"model": "eou-v9", "provider": "acme", "thresholds": {"en": 0.7}}

    assert _describe_option_object(ThirdPartyDetector()) == (
        f'{__name__}.ThirdPartyDetector(model=eou-v9, provider=acme, thresholds={{"en": 0.7}})'
    )


def test_object_without_describe_options_is_its_class_name() -> None:
    # public attributes are not guessed at: a model-like object that does not opt in is
    # reported by class alone, however tempting its `model` looks
    class Opaque:
        model = "m"
        provider = "acme"

    assert _describe_option_object(Opaque()) == f"{__name__}.Opaque"


def test_describe_options_skips_none_and_not_given() -> None:
    class Sparse:
        def describe_options(self) -> dict[str, Any]:
            return {"model": "m", "provider": None, "label": NOT_GIVEN}

    assert _describe_option_object(Sparse()) == f"{__name__}.Sparse(model=m)"


def test_failing_describe_options_falls_back_to_the_class_name() -> None:
    class Broken:
        def describe_options(self) -> dict[str, Any]:
            raise RuntimeError("not ready")

    assert _describe_option_object(Broken()) == f"{__name__}.Broken"


def test_custom_sequence_and_set_values_keep_their_elements() -> None:
    # tts_text_transforms accepts any Sequence; a user-defined one must not collapse to
    # its class name
    class Transforms(Sequence[str]):
        def __init__(self, *items: str) -> None:
            self._items = items

        def __getitem__(self, i: Any) -> Any:
            return self._items[i]

        def __len__(self) -> int:
            return len(self._items)

    class Det:
        def describe_options(self) -> dict[str, Any]:
            return {"model": "m"}

    out = _serialize_option_value(
        {"tts_text_transforms": Transforms("filter_markdown", "filter_emoji"), "s": {2, 1}}
    )
    assert out == {
        "tts_text_transforms": ["filter_markdown", "filter_emoji"],
        "s": [1, 2],
    }
    assert _serialize_option_value(Transforms("a")) == ["a"]
    assert _serialize_option_value([Det()]) == [f"{__name__}.Det(model=m)"]
    _assert_report_safe(out)


def test_customer_prompt_text_is_omitted() -> None:
    # a keyterm-detection prompt override is customer-authored text; it never reaches the
    # report, at any nesting depth
    session = AgentSession(
        stt_context_options={
            "keyterms": ["Acme"],
            "keyterm_detection": {
                "enabled": True,
                "instructions": "Extract product names for Acme customer Jane Doe",
            },
        }
    )
    serialized = _serialize_session_options(session.options)
    detection = serialized["stt_context_options"]["keyterm_detection"]
    assert "instructions" not in detection
    assert detection["enabled"] is True
    assert serialized["stt_context_options"]["lk.pii.keyterms"] == ["Acme"]
    assert "Jane Doe" not in json.dumps(serialized)

    assert _serialize_option_value({"a": {"instructions": "x", "keep": 1}}) == {"a": {"keep": 1}}


def test_nested_containers_and_key_aliases() -> None:
    class Det:
        def describe_options(self) -> dict[str, Any]:
            return {"model": "m"}

    value = {
        "keyterms": ["LiveKit", "Acme"],
        "nested": {"detector": Det(), "flags": (True, 1, 2.5, None)},
    }
    out = _serialize_option_value(value)
    assert out == {
        "lk.pii.keyterms": ["LiveKit", "Acme"],
        "nested": {"detector": f"{__name__}.Det(model=m)", "flags": [True, 1, 2.5, None]},
    }
    _assert_report_safe(out)


def _report(**kwargs: Any) -> SessionReport:
    return SessionReport(
        job_id="job-1",
        room_id="room-1",
        room="test-room",
        options=AgentSession().options,
        events=kwargs.pop("events", []),
        chat_history=ChatContext(kwargs.pop("chat_items", [])),
        **kwargs,
    )


def test_report_to_dict_default_keys() -> None:
    # the keys before agent_name keep their order; the rest are appended
    assert list(_report().to_dict()) == [
        "job_id",
        "room_id",
        "room",
        "events",
        "audio_recording_path",
        "audio_recording_started_at",
        "options",
        "chat_history",
        "timestamp",
        "usage",
        "sdk_version",
        "agent_name",
        "tags",
        "duration_ms",
        "user_turns",
        "errors",
        "close_reason",
    ]


def test_report_to_dict_flags_omit_keys() -> None:
    report = _report()
    full = report.to_dict()

    assert report.to_dict(include_chat_history=False) == {
        k: v for k, v in full.items() if k != "chat_history"
    }
    assert report.to_dict(include_events=False) == {k: v for k, v in full.items() if k != "events"}


def _llm_error() -> LLMError:
    return LLMError(timestamp=0.0, label="llm", error=RuntimeError("x"), recoverable=True)


def _tts_error() -> TTSError:
    return TTSError(timestamp=0.0, label="tts", error=RuntimeError("x"), recoverable=True)


def test_report_to_dict_computed_keys() -> None:
    report = _report(
        agent_name="support",
        tags=["vip"],
        duration=12.5,
        chat_items=[
            ChatMessage(role="user", content=["hi"]),
            ChatMessage(role="assistant", content=["hello"]),
            ChatMessage(role="user", content=["bye"]),
        ],
        model_usage=[
            LLMModelUsage(
                provider="openai",
                model="gpt-4o",
                input_tokens=10,
                output_tokens=5,
                input_cached_tokens=2,
            ),
            TTSModelUsage(provider="cartesia", model="sonic", characters_count=40),
        ],
        events=[
            ErrorEvent(error=_llm_error(), source=MagicMock()),
            ErrorEvent(error=_llm_error(), source=MagicMock()),
            ErrorEvent(error=_tts_error(), source=MagicMock()),
            CloseEvent(reason=CloseReason.ERROR),
            CloseEvent(reason=CloseReason.PARTICIPANT_DISCONNECTED),
        ],
    )

    out = report.to_dict()

    assert out["usage"] == [
        {
            "type": "llm_usage",
            "provider": "openai",
            "model": "gpt-4o",
            "input_tokens": 10,
            "output_tokens": 5,
            "input_cached_tokens": 2,
        },
        {"type": "tts_usage", "provider": "cartesia", "model": "sonic", "characters_count": 40},
    ]
    assert out["agent_name"] == "support"
    assert out["tags"] == ["vip"]
    assert out["duration_ms"] == 12500
    assert out["user_turns"] == 2
    assert out["errors"] == {"llm": 2, "stt": 0, "tts": 1, "realtime": 0, "interruption": 0}
    # the last close event wins
    assert out["close_reason"] == "CR_PARTICIPANT_DISCONNECTED"


def test_report_to_dict_computed_keys_empty_session() -> None:
    out = _report().to_dict()

    assert out["usage"] is None
    assert out["agent_name"] == ""
    assert out["tags"] == []
    assert out["duration_ms"] is None
    assert out["user_turns"] == 0
    assert out["errors"] == {"llm": 0, "stt": 0, "tts": 0, "realtime": 0, "interruption": 0}
    assert out["close_reason"] is None


def test_report_close_reasons_match_proto_enum() -> None:
    # a new SDK close reason the proto enum lacks would fall back to CR_UNKNOWN; fail here instead
    for reason in CloseReason:
        assert _close_reason_name(reason) != "CR_UNKNOWN", reason
    assert _close_reason_name(CloseReason.TASK_COMPLETED) == "CR_COMPLETED"


class _FrameLocal:
    pass


def _raise_with_frame_local(
    exc_type: type[Exception] = RuntimeError, msg: str = "boom"
) -> tuple[Exception, weakref.ref[_FrameLocal]]:
    sentinel = _FrameLocal()
    ref = weakref.ref(sentinel)
    try:
        raise exc_type(msg)
    except exc_type as exc:
        return exc, ref


def test_recorded_events_skips_metrics_and_usage_while_notifying_listeners() -> None:
    session = AgentSession()
    seen_metrics: list[MetricsCollectedEvent] = []
    seen_usage: list[SessionUsageUpdatedEvent] = []
    session.on("metrics_collected", seen_metrics.append)
    session.on("session_usage_updated", seen_usage.append)

    metrics_ev = MetricsCollectedEvent(
        metrics=VADMetrics(
            label="vad",
            timestamp=1.0,
            idle_time=1.0,
            inference_duration_total=0.01,
            inference_count=10,
        )
    )
    usage_ev = SessionUsageUpdatedEvent(usage=AgentSessionUsage(model_usage=[]))

    session.emit("metrics_collected", metrics_ev)
    session.emit("session_usage_updated", usage_ev)

    assert seen_metrics == [metrics_ev]
    assert seen_usage == [usage_ev]
    assert session._recorded_events == []
    assert _report(events=session._recorded_events).to_dict()["events"] == []


def test_recorded_events_strips_overlapping_speech_arrays_without_mutating_live_event() -> None:
    session = AgentSession()
    live_events: list[inference.OverlappingSpeechEvent] = []
    session.on("overlapping_speech", live_events.append)

    speech_input = np.ones(48_000, dtype=np.int16)
    probabilities = np.array([0.1, 0.9], dtype=np.float32)
    ev = inference.OverlappingSpeechEvent(
        is_interruption=True,
        detected_at=12.5,
        overlap_started_at=12.1,
        speech_input=speech_input,
        probabilities=probabilities,
        probability=0.9,
        num_requests=2,
    )
    expected_dump = ev.model_dump()
    expected_json_dump = ev.model_dump(mode="json")

    session.emit("overlapping_speech", ev)

    assert live_events == [ev]
    assert live_events[0].speech_input is speech_input
    assert live_events[0].probabilities is probabilities

    assert len(session._recorded_events) == 1
    recorded = session._recorded_events[0]
    assert isinstance(recorded, inference.OverlappingSpeechEvent)
    assert recorded.speech_input is None
    assert recorded.probabilities is None
    assert recorded.model_dump() == expected_dump
    assert recorded.model_dump(mode="json") == expected_json_dump


async def test_recorded_events_preserves_speech_handle_type_contract() -> None:
    session = AgentSession()
    handle = SpeechHandle.create()
    session.emit(
        "speech_created",
        SpeechCreatedEvent(user_initiated=True, source="say", speech_handle=handle),
    )

    report = _report(events=session._recorded_events)
    assert len(report.events) == 1
    recorded = report.events[0]
    assert recorded.type == "speech_created"
    assert recorded.speech_handle.id == handle.id


def test_recorded_events_detaches_provider_error_and_supports_deepcopy_and_pickle() -> None:
    session = AgentSession()
    live_errors: list[ErrorEvent] = []
    session.on("error", live_errors.append)

    provider = FakeLLM()
    provider_ref = weakref.ref(provider)
    exc, local_ref = _raise_with_frame_local(RuntimeError, "boom")
    err_ev = ErrorEvent(
        error=LLMError(timestamp=1.0, label="llm", error=exc, recoverable=True),
        source=provider,
    )
    expected_dump = err_ev.model_dump()
    expected_json = err_ev.model_dump(mode="json")

    session.emit("error", err_ev)

    assert live_errors[0].source is provider
    assert live_errors[0].error.error is exc

    recorded = session._recorded_events[0]
    assert isinstance(recorded, ErrorEvent)
    assert recorded.model_dump() == expected_dump
    assert recorded.model_dump(mode="json") == expected_json
    assert recorded.source.model == provider.model
    assert recorded.source.provider == provider.provider
    assert str(recorded.error.error) == "RuntimeError('boom')"
    assert recorded.error.error.__traceback__ is None

    # Deep copy, model_copy(deep=True), and pickle must all work on recorded events
    assert copy.copy(recorded.source) == recorded.source
    assert copy.deepcopy(recorded).model_dump() == expected_dump
    assert recorded.model_copy(deep=True).model_dump() == expected_dump
    unpickled = pickle.loads(pickle.dumps(recorded))
    assert unpickled.model_dump() == expected_dump
    assert unpickled.source.model == provider.model
    assert unpickled.source.provider == provider.provider

    live_errors.clear()
    del provider, exc, err_ev, recorded, unpickled
    gc.collect()
    assert provider_ref() is None
    assert local_ref() is None


def test_recorded_events_detaches_toolsets_and_close_errors_while_preserving_custom_models() -> (
    None
):
    class _CustomSource:
        def __repr__(self) -> str:
            return "<CustomSource id=42>"

    class _CustomErrorModel(BaseModel):
        type: str = Field("llm_error", exclude=True)
        label: str = "demo"

    class _ListRootModel(RootModel[list[str]]):
        pass

    session = AgentSession()

    toolset = _CustomSource()
    toolset_ref = weakref.ref(toolset)
    exc1, local1_ref = _raise_with_frame_local(ConnectionError, "mcp down")
    ev1 = ErrorEvent(
        error=ToolsetError(timestamp=1.0, label="mcp", error=exc1, recoverable=True),
        source=toolset,
    )
    dump1 = ev1.model_dump()
    session.emit("error", ev1)

    exc2, local2_ref = _raise_with_frame_local(RuntimeError, "stt closed")
    ev2 = CloseEvent(
        reason=CloseReason.ERROR,
        error=STTError(timestamp=2.0, label="stt", error=exc2, recoverable=False),
    )
    dump2 = ev2.model_dump()
    session.emit("close", ev2)

    # Custom user BaseModel errors and RootModels stay intact without type mutation
    custom_err = _CustomErrorModel()
    ev3 = ErrorEvent(error=custom_err, source="llm")
    dump3 = ev3.model_dump()
    session.emit("error", ev3)

    list_err = _ListRootModel(["a", "b"])
    list_src = _ListRootModel(["src"])
    ev4 = ErrorEvent(error=list_err, source=list_src)
    dump4 = ev4.model_dump()
    session.emit("error", ev4)

    recorded = session._recorded_events
    assert [ev.model_dump() for ev in recorded] == [dump1, dump2, dump3, dump4]
    assert isinstance(recorded[2], ErrorEvent) and isinstance(recorded[2].error, _CustomErrorModel)
    assert isinstance(recorded[3], ErrorEvent) and recorded[3].model_dump()["error"] == ["a", "b"]
    assert copy.deepcopy(recorded)[0].model_dump() == dump1
    assert pickle.loads(pickle.dumps(recorded[:2]))[0].model_dump() == dump1

    report = _report(events=recorded)
    assert report.to_dict()["errors"] == {
        "llm": 1,
        "stt": 0,
        "tts": 0,
        "realtime": 0,
        "interruption": 0,
    }
    assert report.to_dict()["close_reason"] == "CR_ERROR"

    del toolset, exc1, exc2, ev1, ev2, ev3, ev4, custom_err, list_err, list_src, recorded, report
    gc.collect()
    assert toolset_ref() is None
    assert local1_ref() is None
    assert local2_ref() is None


def test_recorded_events_malformed_and_faulty_payloads_never_block_emit_or_report() -> None:
    class _BrokenRepr:
        def __repr__(self) -> str:
            raise RuntimeError("repr exploded")

    class _BrokenProvider(FakeLLM):
        @property
        def model(self) -> str:
            raise RuntimeError("model property failed")

    class _TypedCustomException(RuntimeError):
        type = "tts_error"

    session = AgentSession()
    seen_errors: list[ErrorEvent] = []
    seen_custom: list[Any] = []
    session.on("error", seen_errors.append)
    session.on("user_state_changed", seen_custom.append)

    ev_broken_repr = ErrorEvent(error=_llm_error(), source=_BrokenRepr())
    ev_broken_provider = ErrorEvent(error=_llm_error(), source=_BrokenProvider())
    ev_typed_exc = ErrorEvent(error=_TypedCustomException("synth fail"), source="tts")

    session.emit("error", ev_broken_repr)
    session.emit("error", ev_broken_provider)
    session.emit("error", ev_typed_exc)
    # Non-AgentEvent payloads without a string .type must never block live listeners
    session.emit("user_state_changed", {"a": 1})  # type: ignore[arg-type]
    session.emit("user_state_changed", None)  # type: ignore[arg-type]

    assert seen_errors == [ev_broken_repr, ev_broken_provider, ev_typed_exc]
    assert seen_custom == [{"a": 1}, None]

    error_events = session._recorded_events[:3]
    assert (
        isinstance(error_events[0], ErrorEvent) and repr(error_events[0].source) == "<_BrokenRepr>"
    )

    # Default report.to_dict() (with events included) succeeds even with faulty provider
    out = _report(events=error_events).to_dict()
    assert len(out["events"]) == 3
    assert out["errors"] == {"llm": 2, "stt": 0, "tts": 1, "realtime": 0, "interruption": 0}
    json.dumps(out)
