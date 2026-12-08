"""Dispatch timeline, room connect, and session startup/shutdown telemetry."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from livekit import rtc
from livekit.agents import Agent, AgentSession, JobContext
from livekit.agents.ipc.job_proc_lazy_main import (
    _callback_name,
    _join_timing,
    _not_connected_warning,
    _record_dispatch_timeline,
    _server_timestamp_seconds,
)
from livekit.agents.ipc.proto import JoinTiming, StartJobRequest
from livekit.agents.job import AutoSubscribe, JobAcceptArguments, RunningJobInfo
from livekit.agents.telemetry import session_context, set_tracer_provider, trace_types, tracer
from livekit.protocol import agent as agent_proto

from .fake_session import FakeActions, create_session, run_session
from .trace_schema import assert_trace_well_formed

pytestmark = [pytest.mark.unit, pytest.mark.no_concurrent, pytest.mark.virtual_time]


@pytest.fixture
def span_exporter() -> Iterator[InMemorySpanExporter]:
    original_provider = tracer._tracer_provider
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_tracer_provider(provider)
    try:
        yield exporter
    finally:
        set_tracer_provider(original_provider)
        provider.shutdown()


def _spans(exporter: InMemorySpanExporter, name: str) -> list[ReadableSpan]:
    return [s for s in exporter.get_finished_spans() if s.name == name]


def _job(**state: int) -> agent_proto.Job:
    job = agent_proto.Job(id="AJ_1", dispatch_id="AD_1", agent_name="demo")
    job.room.name = "room-1"
    job.room.sid = "RM_1"
    job.state.worker_id = "W_1"
    job.state.agent_id = "AG_1"
    for k, v in state.items():
        setattr(job.state, k, v)
    return job


def _info(**timestamps: float) -> RunningJobInfo:
    return RunningJobInfo(
        accept_arguments=JobAcceptArguments(name="agent", identity="agent-1", metadata="{}"),
        job=_job(),
        url="wss://example.livekit.cloud",
        token="tok",
        worker_id="W_1",
        fake_job=False,
        **timestamps,
    )


# -- dispatch timeline --


def test_start_job_request_round_trips_dispatch_timestamps() -> None:
    req = StartJobRequest()
    req.running_job = _info(
        received_at=1_700_000_000.1,
        accepted_at=1_700_000_000.2,
        assigned_at=1_700_000_000.5,
        launched_at=1_700_000_000.6,
        received_mono=5000.1,
        accepted_mono=5000.2,
        assigned_mono=5000.5,
        launched_mono=5000.6,
        launched_warm=True,
    )
    buf = io.BytesIO()
    req.write(buf)
    buf.seek(0)

    decoded = StartJobRequest()
    decoded.read(buf)
    out = decoded.running_job
    assert out.job.id == "AJ_1" and out.worker_id == "W_1" and out.token == "tok"
    # sub-millisecond, not approx: a 32-bit float would round all four to the same value
    # (128 s resolution at this magnitude) and every latency would come out as 0
    assert abs(out.received_at - 1_700_000_000.1) < 1e-4
    assert abs(out.accepted_at - 1_700_000_000.2) < 1e-4
    assert abs(out.assigned_at - 1_700_000_000.5) < 1e-4
    assert abs(out.launched_at - 1_700_000_000.6) < 1e-4
    assert out.accepted_at - out.received_at == pytest.approx(0.1, abs=1e-4)
    assert (out.received_mono, out.accepted_mono, out.assigned_mono, out.launched_mono) == (
        5000.1,
        5000.2,
        5000.5,
        5000.6,
    )
    assert out.launched_warm is True


def test_dispatch_timeline_events_and_latencies(span_exporter: InMemorySpanExporter) -> None:
    t0 = 1_700_000_000.0  # realistic unix time: the server timestamp unit detection needs it
    info = _info(received_at=t0, accepted_at=t0 + 0.2, assigned_at=t0 + 0.5, launched_at=t0 + 0.6)
    info.job.state.started_at = int((t0 + 0.05) * 1e9)  # server-side unix nanoseconds

    with tracer.start_as_current_span("job_entrypoint", start_time=int(t0 * 1e9)) as span:
        _record_dispatch_timeline(span, info, entrypoint_started_at=t0 + 1.0)

    [entry] = _spans(span_exporter, "job_entrypoint")
    attrs = entry.attributes or {}
    # adjacent stages, summing to the total
    assert attrs[trace_types.ATTR_JOB_ACCEPT_LATENCY] == pytest.approx(0.2)
    assert attrs[trace_types.ATTR_JOB_ASSIGNMENT_LATENCY] == pytest.approx(0.3)
    assert attrs[trace_types.ATTR_JOB_LAUNCH_LATENCY] == pytest.approx(0.1)
    assert attrs[trace_types.ATTR_JOB_ENTRYPOINT_LATENCY] == pytest.approx(0.4)
    assert attrs[trace_types.ATTR_JOB_DISPATCH_LATENCY] == pytest.approx(1.0)
    # instants are events on the timeline, not raw unix timestamps in the attribute list
    assert not any(k.endswith("_at") for k in attrs)

    ns = 1_000_000_000
    events = {e.name: e.timestamp for e in entry.events}
    assert events["job_received"] == pytest.approx(t0 * ns, abs=1000)
    assert events["job_accepted"] == pytest.approx((t0 + 0.2) * ns, abs=1000)
    assert events["job_assigned"] == pytest.approx((t0 + 0.5) * ns, abs=1000)
    assert events["process_assigned"] == pytest.approx((t0 + 0.6) * ns, abs=1000)
    assert events["entrypoint_started"] == pytest.approx((t0 + 1.0) * ns, abs=1000)
    assert events["job_started_on_server"] == pytest.approx((t0 + 0.05) * ns, abs=1000)
    assert [e.name for e in entry.events] == [
        "job_received",
        "job_accepted",
        "job_assigned",
        "process_assigned",
        "entrypoint_started",
        "job_started_on_server",
    ]


def test_unknown_dispatch_stages_are_skipped(span_exporter: InMemorySpanExporter) -> None:
    # simulation / console / resumed jobs carry no timestamps: nothing is guessed
    with tracer.start_as_current_span("job_entrypoint") as span:
        _record_dispatch_timeline(span, _info(), entrypoint_started_at=1001.0)

    [entry] = _spans(span_exporter, "job_entrypoint")
    attrs = entry.attributes or {}
    assert [e.name for e in entry.events] == ["entrypoint_started"]
    assert not any(k.startswith("lk.job.") and k.endswith("_latency") for k in attrs)


def test_preload_module_does_the_lazy_one_time_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """The warm-up module imports what the first client use would, before any job exists."""
    import importlib
    import sys

    for name in [
        m
        for m in sys.modules
        if m.startswith("openai.resources") or m == "livekit.agents.ipc._preload"
    ]:
        monkeypatch.delitem(sys.modules, name)
    assert "openai.resources" not in sys.modules
    importlib.import_module("livekit.agents.ipc._preload")
    assert "openai.resources" in sys.modules
    assert "livekit.local_inference" in sys.modules  # the local models are loaded
    assert "livekit.rtc._ffi_client" in sys.modules  # the native library is mapped


def test_framework_callbacks_are_not_user_callbacks() -> None:
    from livekit.agents.ipc.job_proc_lazy_main import _is_framework_callback
    from livekit.agents.utils import aio

    async def log_usage() -> None: ...

    assert not _is_framework_callback(log_usage)
    assert not _is_framework_callback(lambda: None)
    assert _is_framework_callback(aio.cancel_and_wait)  # livekit.agents.utils.aio
    assert _is_framework_callback(AgentSession.aclose)


@pytest.mark.parametrize("simulation", [False, True])
def test_startup_redaction_ignores_project_setting_for_simulations(
    monkeypatch: pytest.MonkeyPatch, simulation: bool
) -> None:
    from livekit.agents.telemetry.utils import redaction_enabled
    from livekit.agents.types import ATTRIBUTE_SIMULATOR_DISPATCH

    info = _info()
    info.job.enable_redaction = True
    if simulation:
        info.job.attributes[ATTRIBUTE_SIMULATOR_DISPATCH] = '{"simulationRunId":"run_abc"}'
    ctx = JobContext(
        proc=MagicMock(),
        info=info,
        room=_mock_room(),
        on_connect=lambda: None,
        on_shutdown=lambda reason: None,
        inference_executor=MagicMock(),
    )
    monkeypatch.setattr("livekit.agents.job.get_job_context", lambda **_: ctx)

    assert redaction_enabled() is (not simulation)


def test_job_span_is_back_dated_and_carries_the_join_keys(
    span_exporter: InMemorySpanExporter,
) -> None:
    """The job's root span starts at the availability request."""
    from livekit.agents.ipc.job_proc_lazy_main import _start_job_span

    t0 = 1_700_000_000.0
    info = _info(received_at=t0, accepted_at=t0 + 0.2, assigned_at=t0 + 0.5, launched_at=t0 + 0.6)
    ctx = JobContext(
        proc=MagicMock(),
        info=info,
        room=_mock_room(),
        on_connect=lambda: None,
        on_shutdown=lambda reason: None,
        inference_executor=MagicMock(),
    )
    span = _start_job_span(ctx)
    assert span.is_recording()
    # a child created under it (the session, a connect) nests: the root is a real span
    with tracer.start_as_current_span("agent_session", context=trace.set_span_in_context(span)):
        pass
    span.end()

    [root] = _spans(span_exporter, "job_entrypoint")
    assert root.start_time == pytest.approx(t0 * 1e9, abs=1000)
    attrs = root.attributes or {}
    assert attrs[trace_types.ATTR_JOB_ID] == "AJ_1"
    assert attrs[trace_types.ATTR_DISPATCH_ID] == "AD_1"
    assert attrs[trace_types.ATTR_WORKER_ID] == "W_1"
    assert attrs[trace_types.ATTR_JOB_ACCEPT_LATENCY] == pytest.approx(0.2)
    assert [e.name for e in root.events][:4] == [
        "job_received",
        "job_accepted",
        "job_assigned",
        "process_assigned",
    ]
    [session] = _spans(span_exporter, "agent_session")
    assert session.parent is not None and session.parent.span_id == root.context.span_id


def test_server_timestamp_units() -> None:
    assert _server_timestamp_seconds(1_700_000_000_123_456_789) == pytest.approx(1_700_000_000.123)
    assert _server_timestamp_seconds(1_700_000_000_123) == pytest.approx(1_700_000_000.123)
    assert _server_timestamp_seconds(1_700_000_000) == 1_700_000_000.0


def test_callback_name() -> None:
    async def cleanup(reason: str) -> None: ...

    assert _callback_name(cleanup) == "test_callback_name.<locals>.cleanup"
    assert _callback_name(MagicMock(__qualname__="x.y", __name__="y")) == "x.y"


# -- room_connect --


def _mock_room() -> MagicMock:
    room = MagicMock()
    room.connect = AsyncMock()
    room.isconnected.return_value = False
    room.remote_participants = {}
    room.local_participant.sid = "PA_agent"
    room.local_participant.identity = "agent-1"
    return room


async def test_room_connect_span(span_exporter: InMemorySpanExporter) -> None:
    room = _mock_room()
    ctx = JobContext(
        proc=MagicMock(),
        info=_info(),
        room=room,
        on_connect=lambda: None,
        on_shutdown=lambda reason: None,
        inference_executor=MagicMock(),
    )

    # the entrypoint usually connects before session.start(): the span lands under the
    # job's own span right away, no session needed
    with tracer.start_as_current_span("job_entrypoint") as entrypoint:
        await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
    room.connect.assert_awaited_once()

    [span] = _spans(span_exporter, "room_connect")
    assert span.parent is not None
    assert span.parent.span_id == entrypoint.get_span_context().span_id
    attrs = span.attributes or {}
    assert attrs[trace_types.ATTR_ROOM_NAME] == "room-1"
    assert attrs[trace_types.ATTR_ROOM_SID] == "RM_1"
    assert attrs[trace_types.ATTR_ROOM_AUTO_SUBSCRIBE] == "audio_only"
    assert attrs[trace_types.ATTR_ROOM_E2EE] is False
    assert attrs[trace_types.ATTR_PARTICIPANT_ID] == "PA_agent"
    assert attrs[trace_types.ATTR_PARTICIPANT_IDENTITY] == "agent-1"
    assert attrs[trace_types.ATTR_ROOM_REMOTE_PARTICIPANT_COUNT] == 0


async def test_room_connect_failure_is_an_error_span(span_exporter: InMemorySpanExporter) -> None:
    room = _mock_room()
    room.connect = AsyncMock(side_effect=RuntimeError("token expired"))
    ctx = JobContext(
        proc=MagicMock(),
        info=_info(),
        room=room,
        on_connect=lambda: None,
        on_shutdown=lambda reason: None,
        inference_executor=MagicMock(),
    )

    with pytest.raises(RuntimeError):
        await ctx.connect()

    [span] = _spans(span_exporter, "room_connect")
    assert span.status.status_code.name == "ERROR"
    assert any(e.name == "exception" for e in span.events)


def test_shutdown_callback_wrapper_keeps_the_user_name() -> None:
    ctx = JobContext(
        proc=MagicMock(),
        info=_info(),
        room=_mock_room(),
        on_connect=lambda: None,
        on_shutdown=lambda reason: None,
        inference_executor=MagicMock(),
    )

    async def flush_crm() -> None: ...

    ctx.add_shutdown_callback(flush_crm)
    [wrapped] = ctx._shutdown_callbacks
    assert _callback_name(wrapped).endswith("flush_crm")
    # the wrapper lives in livekit.agents.job; it must not make the user's callback look
    # like one of the framework's own (those get no shutdown_callback span)
    from livekit.agents.ipc.job_proc_lazy_main import _is_framework_callback

    assert wrapped.__module__ == flush_crm.__module__
    assert not _is_framework_callback(wrapped)


# -- SIP join keys --


async def test_sip_participant_attributes_copied_with_only_the_number_tagged(
    span_exporter: InMemorySpanExporter,
) -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 1.0, "Hi", stt_delay=0.1)
    actions.add_llm("Hello", ttft=0.05, duration=0.1)
    actions.add_tts(0.2, ttfb=0.05, duration=0.1)
    session = create_session(actions, speed_factor=4.0)

    sip = MagicMock()
    sip.sid, sip.identity = "PA_sip", "sip_+15550001111"
    sip.kind = rtc.ParticipantKind.PARTICIPANT_KIND_SIP
    sip.attributes = {
        "sip.callID": "SCL_abc",
        "sip.trunkID": "ST_xyz",
        "sip.trunkPhoneNumber": "+15550009999",
        "sip.phoneNumber": "+15550001111",
        "sip.h.x-custom": "route-7",
        "unrelated": "ignored",
    }

    # link the SIP participant once the session is up; run_session owns start/close so the
    # fake pipeline and the transcript synchronizer are torn down cleanly
    linked_once = False

    def _link(ev: object) -> None:
        nonlocal linked_once
        if not linked_once:
            linked_once = True
            session._on_room_io_participant_linked(sip)

    session.on("agent_state_changed", _link)
    await run_session(session, Agent(instructions="test"), drain_delay=0.5)

    [root] = _spans(span_exporter, "agent_session")
    attrs = root.attributes or {}
    # the customer's own identifiers stay plain
    assert attrs["lk.sip.callID"] == "SCL_abc"
    assert attrs["lk.sip.trunkID"] == "ST_xyz"
    assert attrs["lk.sip.trunkPhoneNumber"] == "+15550009999"
    assert attrs["lk.sip.h.x-custom"] == "route-7"
    # the end user's number is the one PII value
    assert attrs[trace_types.ATTR_SIP_PHONE_NUMBER] == "+15550001111"
    assert "lk.sip.phoneNumber" not in attrs
    assert "lk.sip.unrelated" not in attrs
    [linked] = [e for e in root.events if e.name == "participant_linked"]
    assert (linked.attributes or {})[trace_types.ATTR_PARTICIPANT_KIND] == "PARTICIPANT_KIND_SIP"
    # the whole tree, not just the edges this test names (tests/trace_schema.py)
    assert_trace_well_formed(span_exporter.get_finished_spans())


# -- startup spans are never current --


def _live_session_job(root: trace.Span, start: trace.Span | None) -> MagicMock:
    """A job whose primary session is running: root span set, startup span while starting."""
    session = MagicMock()
    session._root_span_context = trace.set_span_in_context(root)
    session._session_start_context = trace.set_span_in_context(start) if start else None
    job = MagicMock()
    job._primary_agent_session = session
    return job


async def test_detached_span_is_not_current_and_takes_its_parent(
    span_exporter: InMemorySpanExporter,
) -> None:
    with tracer.start_as_current_span("agent_session") as root:
        parent = tracer.start_span("session_start")
        with tracer.detached_span(
            "publish_audio_output", context=trace.set_span_in_context(parent)
        ) as span:
            # a task spawned here inherits the ambient context, not the detached span
            assert trace.get_current_span() is root
            inherited = await asyncio.create_task(_current_span_name())
            assert inherited == "agent_session"
        parent.end()
    [published] = _spans(span_exporter, "publish_audio_output")
    assert published.parent is not None
    assert published.parent.span_id == parent.get_span_context().span_id
    assert span.end_time is not None  # type: ignore[attr-defined]


async def _current_span_name() -> str:
    return getattr(trace.get_current_span(), "name", "<none>")


async def test_detached_span_records_the_exception(span_exporter: InMemorySpanExporter) -> None:
    with pytest.raises(RuntimeError), tracer.detached_span("wait_for_participant"):
        raise RuntimeError("no one came")
    [span] = _spans(span_exporter, "wait_for_participant")
    assert span.status.status_code.name == "ERROR"


async def test_room_connect_during_start_nests_under_session_start_without_leaking(
    span_exporter: InMemorySpanExporter,
) -> None:
    """room.connect() runs with agent_session current, so its event tasks never inherit startup."""
    with tracer.start_as_current_span("agent_session") as root:
        start = tracer.start_span("session_start")
        job = _live_session_job(root, start)
        with session_context.session_span("room_connect", job_ctx=job):
            assert trace.get_current_span() is root
            assert await asyncio.create_task(_current_span_name()) == "agent_session"
        start.end()
        # after startup the same call parents to the ambient span
        with session_context.session_span("room_connect", job_ctx=_live_session_job(root, None)):
            assert trace.get_current_span() is root

    connects = _spans(span_exporter, "room_connect")
    assert len(connects) == 2
    assert connects[0].parent is not None
    assert connects[0].parent.span_id == start.get_span_context().span_id
    assert connects[1].parent is not None
    assert connects[1].parent.span_id == root.get_span_context().span_id


# -- session_start / session_close --


async def test_session_lifecycle_spans_and_events(span_exporter: InMemorySpanExporter) -> None:
    actions = FakeActions()
    actions.add_user_speech(0.5, 1.5, "Hello there", stt_delay=0.1)
    actions.add_llm("Hi!", ttft=0.1, duration=0.2)
    actions.add_tts(0.5, ttfb=0.1, duration=0.2)

    session = create_session(actions, speed_factor=2.0)

    def _on_close(_: object) -> None:
        # a close handler's work (a transcript upload, say) belongs to the close
        with tracer.start_as_current_span("rpc_call"):
            pass

    session.on("close", _on_close)
    await run_session(session, Agent(instructions="test"), drain_delay=1.0)

    [root] = _spans(span_exporter, "agent_session")
    [start] = _spans(span_exporter, "session_start")
    assert start.parent is not None and start.parent.span_id == root.context.span_id

    # startup work nests under session_start
    [activity_start] = _spans(span_exporter, "start_agent_activity")
    assert activity_start.parent is not None
    assert activity_start.parent.span_id == start.context.span_id
    [toolsets] = _spans(span_exporter, "setup_toolsets")
    assert toolsets.parent is not None
    assert toolsets.parent.span_id == activity_start.context.span_id
    assert start.end_time is not None and activity_start.end_time is not None
    assert start.end_time >= activity_start.end_time

    # the long-lived pipeline is not re-parented: turns stay directly under agent_session
    # (user_turn is pinned to the root explicitly: a late STT final during session_close
    # used to nest it under the close span)
    for name in ("user_turn", "agent_turn"):
        for turn in _spans(span_exporter, name):
            assert turn.parent is not None
            assert turn.parent.span_id == root.context.span_id, name

    # teardown as one bar with the reason, drain nested inside it
    [close] = _spans(span_exporter, "session_close")
    assert close.parent is not None and close.parent.span_id == root.context.span_id
    assert (close.attributes or {})[trace_types.ATTR_CLOSE_REASON] == "user_initiated"
    # run_session drains once before closing (a sibling); the close's own drain nests inside
    drains = _spans(span_exporter, "drain_agent_activity")
    assert any(d.parent is not None and d.parent.span_id == close.context.span_id for d in drains)
    # the close covers the close event and room io too, and the session ends after all of it:
    # nothing emitted while closing lands under an already ended span
    [handler_work] = _spans(span_exporter, "rpc_call")
    assert handler_work.parent is not None
    assert handler_work.parent.span_id == close.context.span_id
    assert close.end_time is not None and root.end_time is not None
    assert handler_work.end_time is not None
    assert handler_work.end_time <= close.end_time <= root.end_time
    assert session._root_span_context is None

    # aclose() ran in this task and must not leave session_close current: the caller's later
    # spans (a shutdown callback's work, say) would nest under the ended close. start() leaves
    # agent_session current in the caller's task by design, so that is what is current now.
    current = trace.get_current_span().get_span_context()
    assert current.span_id == root.context.span_id

    # state timeline on the root span
    agent_states = [e for e in root.events if e.name == "agent_state_changed"]
    transitions = [
        (
            (e.attributes or {})[trace_types.ATTR_OLD_STATE],
            (e.attributes or {})[trace_types.ATTR_NEW_STATE],
        )
        for e in agent_states
    ]
    assert ("initializing", "listening") in transitions
    assert any(new == "speaking" for _, new in transitions)
    user_states = [e for e in root.events if e.name == "user_state_changed"]
    assert any((e.attributes or {})[trace_types.ATTR_NEW_STATE] == "speaking" for e in user_states)
    # the whole tree, not just the edges this test names (tests/trace_schema.py)
    assert_trace_well_formed(span_exporter.get_finished_spans())


# -- join timing --


def test_join_timing_instants() -> None:
    info = _info(
        received_mono=100.0,
        accepted_mono=100.2,
        assigned_mono=100.5,
        launched_mono=100.6,
        launched_warm=True,
    )
    timing = _join_timing(
        info,
        entrypoint_started_mono=101.0,
        connect_called_mono=103.0,
        connected_mono=103.25,
    )
    assert timing == agent_proto.JobJoinTiming(
        offer_received_us=100_000_000,
        accepted_us=100_200_000,
        assignment_received_us=100_500_000,
        launched_us=100_600_000,
        launch_warm=True,
        entrypoint_started_us=101_000_000,
        connect_called_us=103_000_000,
        connected_us=103_250_000,
    )


def test_join_timing_unknown_stage_sends_nothing() -> None:
    # simulation / console / resumed jobs carry no worker stamps
    assert _join_timing(_info(), 101.0, 103.0, 103.25) is None


def test_join_timing_ipc_round_trip() -> None:
    msg = JoinTiming(timing=agent_proto.JobJoinTiming(accepted_us=7, connected_us=9))
    buf = io.BytesIO()
    msg.write(buf)
    buf.seek(0)
    decoded = JoinTiming()
    decoded.read(buf)
    assert decoded == msg


async def test_connect_stamps_call_and_transport_connected() -> None:
    room = _mock_room()
    ctx = JobContext(
        proc=MagicMock(),
        info=_info(),
        room=room,
        on_connect=lambda: None,
        on_shutdown=lambda reason: None,
        inference_executor=MagicMock(),
    )
    await ctx.connect()
    assert 0 < ctx._connect_called_mono <= ctx._connected_mono


def test_not_connected_warning_when_connect_never_called() -> None:
    assert "never invoked" in _not_connected_warning(0.0, 110.0)


def test_not_connected_warning_when_connect_was_called_late() -> None:
    # the entrypoint spent 9.5 s on its own work before it called connect()
    msg = _not_connected_warning(109.5, 110.0)
    assert "called only 0.5s ago" in msg
    assert "never invoked" not in msg
    assert "has not succeeded" not in msg
    # at the threshold, the wait counts as a slow connection
    assert "has not succeeded" in _not_connected_warning(108.0, 110.0)


async def test_not_connected_warning_while_connect_is_still_running() -> None:
    # the first connection attempt hangs, as when the server drops it and the SDK waits
    # out its timeout before retrying
    room = _mock_room()
    release = asyncio.Event()

    async def _slow_connect(*args: object, **kwargs: object) -> None:
        await release.wait()

    room.connect = AsyncMock(side_effect=_slow_connect)
    connected: list[bool] = []
    ctx = JobContext(
        proc=MagicMock(),
        info=_info(),
        room=room,
        on_connect=lambda: connected.append(True),
        on_shutdown=lambda reason: None,
        inference_executor=MagicMock(),
    )
    connect_task = asyncio.create_task(ctx.connect())
    await asyncio.sleep(0.05)

    # on_connect has not fired, so the job looks unconnected after 10 s, but connect() was called
    assert not connected
    assert ctx._connect_called_mono > 0
    msg = _not_connected_warning(ctx._connect_called_mono, ctx._connect_called_mono + 10.0)
    assert "never invoked" not in msg
    assert "called 10.0s ago but has not succeeded" in msg

    release.set()
    await connect_task
    assert connected
