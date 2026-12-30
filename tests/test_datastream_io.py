from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from livekit import rtc
from livekit.agents.voice.avatar import AudioSegmentEnd, _datastream_io as ds
from livekit.agents.voice.recorder_io.recorder_io import RecorderAudioOutput
from livekit.agents.voice.transcription.synchronizer import TranscriptSynchronizer

from .fake_io import FakeTextOutput
from .test_audio_sink_proxy import _PassthroughWrapper

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


def _frame() -> rtc.AudioFrame:
    return rtc.AudioFrame.create(sample_rate=24000, num_channels=1, samples_per_channel=240)


def _finish(output: ds.DataStreamAudioOutput, *, interrupted: bool = False) -> None:
    data = MagicMock(spec=rtc.RpcInvocationData)
    data.caller_identity = "avatar"
    data.payload = json.dumps({"playback_position": 0.01, "interrupted": interrupted})
    assert output._handle_playback_finished(data) == "ok"


@pytest.fixture
def clear_buffer_timeout() -> float | None:
    return 2.0


@pytest.fixture
def wait_playback_start() -> bool:
    return False


@pytest.fixture
def playback_start_timeout() -> float | None:
    return 5.0


def _started(output: ds.DataStreamAudioOutput) -> None:
    data = MagicMock(spec=rtc.RpcInvocationData)
    data.caller_identity = "avatar"
    assert output._handle_playback_started(data) == "ok"


@pytest.fixture
async def sink(
    monkeypatch: pytest.MonkeyPatch,
    clear_buffer_timeout: float | None,
    wait_playback_start: bool,
    playback_start_timeout: float | None,
) -> AsyncIterator[tuple[ds.DataStreamAudioOutput, MagicMock]]:
    room = MagicMock()
    room.isconnected.return_value = True
    room.local_participant._rpc_handlers = {}
    room.local_participant.perform_rpc = AsyncMock(return_value="")
    writer = MagicMock(spec=rtc.ByteStreamWriter)
    writer.write = AsyncMock()
    writer.aclose = AsyncMock()
    room.local_participant.stream_bytes = AsyncMock(return_value=writer)
    monkeypatch.setattr(ds.utils, "wait_for_participant", AsyncMock())

    output = ds.DataStreamAudioOutput(
        room,
        destination_identity="avatar",
        clear_buffer_timeout=clear_buffer_timeout,
        wait_playback_start=wait_playback_start,
        playback_start_timeout=playback_start_timeout,
    )
    await output._start_task()
    try:
        yield output, room
    finally:
        output._cancel_playback_start_timeout()
        await asyncio.gather(*output._tasks)
        ds.DataStreamAudioOutput._playback_finished_handlers.pop("avatar", None)
        ds.DataStreamAudioOutput._playback_started_handlers.pop("avatar", None)


@pytest.mark.parametrize("clear_buffer_timeout", [None])
@pytest.mark.parametrize("rpc_pending", [False, True])
async def test_clear_without_timeout_does_not_block_next_reply(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock], rpc_pending: bool
) -> None:
    leaf, room = sink
    output = _PassthroughWrapper(next_in_chain=leaf)
    await output.capture_frame(_frame())
    output.flush()
    response = asyncio.Event()
    called = asyncio.Event()
    if not rpc_pending:
        response.set()

    async def clear_rpc(**_kwargs: object) -> str:
        called.set()
        await response.wait()
        return ""

    room.local_participant.perform_rpc.side_effect = clear_rpc
    output.clear_buffer()
    await called.wait()
    try:
        await asyncio.wait_for(output.capture_frame(_frame()), timeout=1.0)
        output.flush()
        await asyncio.sleep(3.0)
        assert room.local_participant.stream_bytes.await_count == 2
        assert output._pending_playback_count == 2

        response.set()
        await asyncio.wait_for(asyncio.gather(*leaf._tasks), timeout=1.0)
        assert output._pending_playback_count == 2
    finally:
        response.set()
        while leaf._pending_playback_count:
            _finish(leaf)


@pytest.mark.parametrize("clear_buffer_timeout", [None])
@pytest.mark.parametrize("rpc_fails", [False, True])
async def test_clear_without_timeout_sends_overlapping_requests(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock], rpc_fails: bool
) -> None:
    output, room = sink
    calls: asyncio.Queue[asyncio.Future[str]] = asyncio.Queue()
    responses: list[asyncio.Future[str]] = []

    async def clear_rpc(**_kwargs: object) -> str:
        response = asyncio.Future[str]()
        calls.put_nowait(response)
        return await response

    room.local_participant.perform_rpc.side_effect = clear_rpc
    try:
        for _ in range(2):
            await asyncio.wait_for(output.capture_frame(_frame()), timeout=1.0)
            output.flush()
            output.clear_buffer()
            responses.append(await asyncio.wait_for(calls.get(), timeout=1.0))

        # The later clear can succeed before the first clear returns.
        responses[1].set_result("")
        if rpc_fails:
            responses[0].set_exception(RuntimeError("clear failed"))
        else:
            responses[0].set_result("")
        await asyncio.wait_for(asyncio.gather(*output._tasks), timeout=1.0)
        await asyncio.sleep(3.0)
        assert output._pending_playback_count == (1 if rpc_fails else 2)
        assert room.local_participant.perform_rpc.await_count == 2
    finally:
        for response in responses:
            if not response.done():
                response.set_result("")
        while output._pending_playback_count:
            _finish(output)


@pytest.mark.parametrize("clear_buffer_timeout", [None])
async def test_clear_rpc_failure_keeps_boundary_before_task_starts(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    await output.capture_frame(_frame())
    output.flush()
    room.local_participant.perform_rpc.side_effect = RuntimeError("clear failed")

    output.clear_buffer()
    await output.capture_frame(_frame())
    output.flush()
    await asyncio.gather(*output._tasks)
    assert output._pending_playback_count == 1

    _finish(output)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert not event.interrupted


@pytest.mark.parametrize("clear_buffer_timeout", [None])
@pytest.mark.parametrize("remote_finishes", [0, 1, 2, 3])
async def test_clear_without_timeout_rpc_failure_finishes_only_original_segments(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock], remote_finishes: int
) -> None:
    output, room = sink
    for _ in range(2):
        await output.capture_frame(_frame())
        output.flush()
    response = asyncio.Future[str]()
    called = asyncio.Event()
    on_finish = MagicMock()
    output.on("playback_finished", on_finish)

    async def clear_rpc(**_kwargs: object) -> str:
        called.set()
        return await response

    room.local_participant.perform_rpc.side_effect = clear_rpc
    output.clear_buffer()
    await called.wait()
    try:
        await asyncio.wait_for(output.capture_frame(_frame()), timeout=1.0)
        output.flush()
        for _ in range(remote_finishes):
            _finish(output)
        response.set_exception(RuntimeError("clear failed"))
        await asyncio.wait_for(asyncio.gather(*output._tasks), timeout=1.0)

        assert on_finish.call_count == max(2, remote_finishes)
        assert output._pending_playback_count == (0 if remote_finishes == 3 else 1)
        if output._pending_playback_count:
            _finish(output)
        event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
        assert not event.interrupted
    finally:
        if not response.done():
            response.set_result("")
        while output._pending_playback_count:
            _finish(output)


@pytest.mark.parametrize("prior_reply", [False, True])
async def test_empty_clear_does_not_finish_next_reply(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock], prior_reply: bool
) -> None:
    leaf, room = sink
    output = RecorderAudioOutput(
        recording_io=MagicMock(recording=False), audio_output=leaf, on_played=MagicMock()
    )
    if prior_reply:
        await output.capture_frame(_frame())
        output.flush()
        _finish(leaf)
        await output.wait_for_playout()

    # The interrupted reply never reached capture_frame().
    output.flush()
    output.clear_buffer()
    await asyncio.gather(*leaf._tasks)

    async def slow_write(_data: bytes) -> None:
        await asyncio.sleep(3.0)

    room.local_participant.stream_bytes.return_value.write.side_effect = slow_write
    await output.capture_frame(_frame())
    output.flush()
    _finish(leaf)

    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert not event.interrupted


@pytest.mark.parametrize("next_reply_started", [False, True])
async def test_clear_response_after_finish_does_not_finish_next_reply(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock], next_reply_started: bool
) -> None:
    output, room = sink
    await output.capture_frame(_frame())
    output.flush()

    response = asyncio.Event()
    called = asyncio.Event()

    async def clear_rpc(**_kwargs: object) -> str:
        called.set()
        await response.wait()
        return ""

    room.local_participant.perform_rpc.side_effect = clear_rpc
    output.clear_buffer()
    await called.wait()
    _finish(output, interrupted=True)
    await output.wait_for_playout()

    capture_task = None
    if next_reply_started:
        capture_task = asyncio.create_task(output.capture_frame(_frame()))
        await asyncio.sleep(0)
    response.set()
    await asyncio.gather(*output._tasks)
    if capture_task is not None:
        await capture_task
    else:
        await output.capture_frame(_frame())
    await asyncio.sleep(3.0)
    output.flush()
    _finish(output)

    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert not event.interrupted


async def test_remote_finish_releases_clear_before_timeout(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, _ = sink
    await output.capture_frame(_frame())
    output.flush()
    output.clear_buffer()
    await asyncio.sleep(0)
    _finish(output, interrupted=True)
    await asyncio.gather(*output._tasks)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert event.interrupted

    await output.capture_frame(_frame())
    await asyncio.sleep(3.0)
    output.flush()
    _finish(output)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert not event.interrupted


async def test_new_segment_waits_for_clear_rpc_and_keeps_its_finish(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    await output.capture_frame(_frame())
    output.flush()
    interrupted_waiter = asyncio.create_task(output.wait_for_playout())
    await asyncio.sleep(0)

    called = asyncio.Event()
    response = asyncio.Event()

    async def clear_rpc(**_kwargs: object) -> str:
        called.set()
        await response.wait()
        return ""

    room.local_participant.perform_rpc.side_effect = clear_rpc
    output.clear_buffer()
    await called.wait()
    capture_task = asyncio.create_task(output.capture_frame(_frame()))
    try:
        await asyncio.sleep(0)
        assert room.local_participant.stream_bytes.await_count == 1
        response.set()
        await asyncio.sleep(0)
        assert room.local_participant.stream_bytes.await_count == 1
        await capture_task
        output.flush()

        event = await asyncio.wait_for(interrupted_waiter, timeout=3.0)
        assert event.interrupted
        assert output._pending_playback_count == 1

        _finish(output)
        event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
        assert not event.interrupted
    finally:
        response.set()
        await asyncio.gather(capture_task, return_exceptions=True)
        interrupted_waiter.cancel()
        await asyncio.gather(interrupted_waiter, return_exceptions=True)


@pytest.mark.parametrize("remote_finished", [False, True])
@pytest.mark.parametrize("with_recorder", [False, True])
async def test_cancelled_capture_releases_wrapper_without_cancelling_clear(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock], remote_finished: bool, with_recorder: bool
) -> None:
    leaf, room = sink
    inner = (
        RecorderAudioOutput(
            recording_io=MagicMock(recording=False), audio_output=leaf, on_played=MagicMock()
        )
        if with_recorder
        else leaf
    )
    output = _PassthroughWrapper(next_in_chain=inner)
    await output.capture_frame(_frame())
    output.flush()
    called = asyncio.Event()
    response = asyncio.Event()

    async def clear_rpc(**_kwargs: object) -> str:
        called.set()
        await response.wait()
        return ""

    room.local_participant.perform_rpc.side_effect = clear_rpc
    output.clear_buffer()
    await called.wait()
    if remote_finished:
        _finish(leaf, interrupted=True)
    capture_task = asyncio.create_task(output.capture_frame(_frame()))
    try:
        await asyncio.sleep(0)
        capture_task.cancel()
        await asyncio.gather(capture_task, return_exceptions=True)
        output.flush()
        output.clear_buffer()
        response.set()
        await asyncio.gather(*leaf._tasks)

        event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
        assert event.interrupted
        assert event.playback_position == 0
        assert room.local_participant.perform_rpc.await_count == 1

        await output.capture_frame(_frame())
        output.flush()
        _finish(leaf)
        event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
        assert not event.interrupted
    finally:
        response.set()
        capture_task.cancel()
        await asyncio.gather(capture_task, return_exceptions=True)


async def test_cancelled_capture_preserves_next_reply_captions(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    leaf, room = sink
    text = FakeTextOutput()
    sync = TranscriptSynchronizer(next_in_chain_audio=leaf, next_in_chain_text=text)
    output = _PassthroughWrapper(next_in_chain=sync.audio_output)
    called = asyncio.Event()
    response = asyncio.Event()

    async def clear_rpc(**_kwargs: object) -> str:
        called.set()
        await response.wait()
        return ""

    room.local_participant.perform_rpc.side_effect = clear_rpc
    try:
        await sync.text_output.capture_text("first reply")
        sync.text_output.flush()
        await output.capture_frame(_frame())
        output.flush()
        output.clear_buffer()
        await called.wait()
        _finish(leaf, interrupted=True)
        await sync.barrier()

        capture_task = asyncio.create_task(output.capture_frame(_frame()))
        for _ in range(3):
            await asyncio.sleep(0)
        capture_task.cancel()
        await asyncio.gather(capture_task, return_exceptions=True)
        output.flush()
        output.clear_buffer()
        await sync.barrier()

        await sync.text_output.capture_text("future reply captions")
        sync.text_output.flush()
        capture_task = asyncio.create_task(output.capture_frame(_frame()))
        for _ in range(3):
            await asyncio.sleep(0)
        response.set()
        await capture_task
        output.flush()
        _finish(leaf)
        await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
        await sync.barrier()
        assert "future reply captions" in "".join(text._messages)
    finally:
        response.set()
        await asyncio.gather(*leaf._tasks)
        await sync.aclose()


async def test_cancelled_write_preserves_next_reply_captions(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    leaf, room = sink
    text = FakeTextOutput()
    sync = TranscriptSynchronizer(next_in_chain_audio=leaf, next_in_chain_text=text)
    output = sync.audio_output
    writing = asyncio.Event()
    called = asyncio.Event()
    response = asyncio.Event()

    async def write(_data: bytes) -> None:
        if not writing.is_set():
            writing.set()
            await asyncio.Event().wait()

    async def clear_rpc(**_kwargs: object) -> str:
        called.set()
        await response.wait()
        return ""

    room.local_participant.stream_bytes.return_value.write.side_effect = write
    room.local_participant.perform_rpc.side_effect = clear_rpc
    capture_task = asyncio.create_task(output.capture_frame(_frame()))
    try:
        await writing.wait()
        capture_task.cancel()
        await asyncio.gather(capture_task, return_exceptions=True)
        output.flush()
        output.clear_buffer()
        await called.wait()
        await sync.barrier()

        await sync.text_output.capture_text("future reply captions")
        sync.text_output.flush()
        response.set()
        await output.capture_frame(_frame())
        output.flush()
        _finish(leaf)
        await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
        await sync.barrier()
        assert "future reply captions" in "".join(text._messages)
    finally:
        response.set()
        capture_task.cancel()
        await asyncio.gather(capture_task, *leaf._tasks, return_exceptions=True)
        await sync.aclose()


@pytest.mark.parametrize("remote_finishes", [0, 1, 2])
async def test_clear_fallback_finishes_only_segments_at_clear_boundary(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock], remote_finishes: int
) -> None:
    output, _ = sink
    for _ in range(2):
        await output.capture_frame(_frame())
        output.flush()
    interrupted_waiter = asyncio.create_task(output.wait_for_playout())
    await asyncio.sleep(0)
    output.clear_buffer()
    await asyncio.sleep(0)
    for _ in range(remote_finishes):
        _finish(output, interrupted=True)

    await output.capture_frame(_frame())
    output.flush()
    event = await asyncio.wait_for(interrupted_waiter, timeout=3.0)
    assert event.interrupted
    assert output._pending_playback_count == 1

    _finish(output)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert not event.interrupted


@pytest.mark.parametrize("rpc_fails", [False, True])
async def test_clear_fallback_releases_waiter_and_preserves_next_reply(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock], rpc_fails: bool
) -> None:
    output, room = sink
    if rpc_fails:
        room.local_participant.perform_rpc.side_effect = RuntimeError("clear failed")

    await output.capture_frame(_frame())
    output.flush()
    waiter = asyncio.create_task(output.wait_for_playout())
    await asyncio.sleep(0)
    output.clear_buffer()

    event = await asyncio.wait_for(waiter, timeout=3.0)
    assert event.interrupted
    assert event.playback_position == pytest.approx(0.01)

    await output.capture_frame(_frame())
    output.flush()
    _finish(output)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert not event.interrupted


# -- DataStreamAudioOutput: lk.playback_started that never arrives must not wedge playout


def _clear_rpc_count(room: MagicMock) -> int:
    return sum(
        1
        for call in room.local_participant.perform_rpc.await_args_list
        if call.kwargs.get("method") == ds.RPC_CLEAR_BUFFER
    )


@pytest.mark.parametrize("wait_playback_start", [True])
async def test_playback_start_timeout_clears_remote_and_waits_for_avatar_finish(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    writer = room.local_participant.stream_bytes.return_value
    on_started = MagicMock()
    on_finish = MagicMock()
    output.on("playback_started", on_started)
    output.on("playback_finished", on_finish)

    await output.capture_frame(_frame())
    await output.capture_frame(_frame())  # same segment: one flush, one timer
    await asyncio.sleep(6.0)
    assert _clear_rpc_count(room) == 0
    assert output._playback_start_atask is None

    output.flush()
    await asyncio.sleep(0)
    assert writer.aclose.await_count == 1

    await asyncio.sleep(4.0)
    assert _clear_rpc_count(room) == 0

    await asyncio.sleep(1.5)
    assert _clear_rpc_count(room) == 1
    # the segment is not finished locally: the avatar answers the clear
    assert output._pending_playback_count == 1
    on_finish.assert_not_called()

    _finish(output, interrupted=True)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert event.interrupted
    assert event.playback_position == pytest.approx(0.01)

    # no local finish once the clear fallback would have fired
    await asyncio.sleep(5.0)
    assert on_finish.call_count == 1
    assert _clear_rpc_count(room) == 1

    # the next segment proceeds normally
    await asyncio.wait_for(output.capture_frame(_frame()), timeout=1.0)
    output.flush()
    assert room.local_participant.stream_bytes.await_count == 2
    _started(output)
    _finish(output)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert not event.interrupted
    on_started.assert_called_once()
    assert on_finish.call_count == 2


@pytest.mark.parametrize("wait_playback_start", [True])
@pytest.mark.parametrize("rpc_fails", [False, True])
async def test_playback_start_timeout_falls_back_when_avatar_never_finishes(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock], rpc_fails: bool
) -> None:
    output, room = sink
    if rpc_fails:
        room.local_participant.perform_rpc.side_effect = RuntimeError("clear failed")
    on_finish = MagicMock()
    output.on("playback_finished", on_finish)

    await output.capture_frame(_frame())
    output.flush()

    await asyncio.sleep(5.5)
    assert room.local_participant.perform_rpc.await_count == 1
    if not rpc_fails:
        # still waiting for the avatar within clear_buffer_timeout
        assert output._pending_playback_count == 1
        await asyncio.sleep(1.0)
        assert output._pending_playback_count == 1
        await asyncio.sleep(1.0)

    assert output._pending_playback_count == 0
    on_finish.assert_called_once()
    event = on_finish.call_args.args[0]
    assert event.interrupted
    assert event.playback_position == 0.0

    # a late answer from the avatar doesn't finish anything else
    _finish(output, interrupted=True)
    assert on_finish.call_count == 1

    room.local_participant.perform_rpc.side_effect = None
    await asyncio.wait_for(output.capture_frame(_frame()), timeout=1.0)
    output.flush()
    _started(output)
    _finish(output)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert not event.interrupted
    assert on_finish.call_count == 2


@pytest.mark.parametrize("wait_playback_start", [True])
@pytest.mark.parametrize("clear_buffer_timeout", [None])
@pytest.mark.parametrize("rpc_fails", [False, True])
async def test_playback_start_timeout_without_clear_timeout(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock], rpc_fails: bool
) -> None:
    output, room = sink
    if rpc_fails:
        room.local_participant.perform_rpc.side_effect = RuntimeError("clear failed")

    await output.capture_frame(_frame())
    output.flush()
    await asyncio.sleep(5.5)
    assert room.local_participant.perform_rpc.await_count == 1

    if rpc_fails:
        # a failed RPC is the only local exit
        assert output._pending_playback_count == 0
        return

    await asyncio.sleep(60.0)
    assert output._pending_playback_count == 1
    _finish(output, interrupted=True)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert event.interrupted


@pytest.mark.parametrize("wait_playback_start", [True])
async def test_blocked_write_does_not_start_playback_start_timeout(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    writer = room.local_participant.stream_bytes.return_value
    release = asyncio.Event()

    async def write(_data: bytes) -> None:
        await release.wait()

    writer.write.side_effect = write
    capture_task = asyncio.create_task(output.capture_frame(_frame()))
    try:
        await asyncio.sleep(6.0)
        assert _clear_rpc_count(room) == 0
        assert not capture_task.done()
        writer.aclose.assert_not_awaited()

        release.set()
        await asyncio.wait_for(capture_task, timeout=1.0)
        output.flush()
        await asyncio.sleep(5.5)
        assert _clear_rpc_count(room) == 1
        assert writer.aclose.await_count == 1
    finally:
        release.set()
        await asyncio.gather(capture_task, return_exceptions=True)
        _finish(output, interrupted=True)


@pytest.mark.parametrize("wait_playback_start", [True])
async def test_next_segment_waits_for_playback_start_timeout_clear(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    called = asyncio.Event()
    response = asyncio.Event()

    async def clear_rpc(**_kwargs: object) -> str:
        called.set()
        await response.wait()
        return ""

    room.local_participant.perform_rpc.side_effect = clear_rpc
    await output.capture_frame(_frame())
    output.flush()
    await asyncio.wait_for(called.wait(), timeout=6.0)

    capture_task = asyncio.create_task(output.capture_frame(_frame()))
    try:
        await asyncio.sleep(0)
        assert room.local_participant.stream_bytes.await_count == 1
        response.set()
        await asyncio.sleep(0)
        # the RPC returned, but the avatar hasn't finished the cleared segment yet
        assert room.local_participant.stream_bytes.await_count == 1

        _finish(output, interrupted=True)
        await asyncio.wait_for(capture_task, timeout=1.0)
        assert room.local_participant.stream_bytes.await_count == 2
        output.flush()
        _started(output)
        _finish(output)
        event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
        assert not event.interrupted
    finally:
        response.set()
        await asyncio.gather(capture_task, return_exceptions=True)


@pytest.mark.parametrize("wait_playback_start", [True])
async def test_next_segment_waits_for_the_earlier_segment_to_finish(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    await output.capture_frame(_frame())
    output.flush()
    _started(output)

    capture_task = asyncio.create_task(output.capture_frame(_frame()))
    try:
        await asyncio.sleep(1.0)
        assert not capture_task.done()
        assert room.local_participant.stream_bytes.await_count == 1
        assert output._pending_playback_count == 1

        _finish(output)
        await asyncio.wait_for(capture_task, timeout=1.0)
        assert room.local_participant.stream_bytes.await_count == 2
        output.flush()

        # the held segment gets a full deadline of its own
        await asyncio.sleep(4.0)
        assert _clear_rpc_count(room) == 0
        await asyncio.sleep(1.5)
        assert _clear_rpc_count(room) == 1
        _finish(output, interrupted=True)
        event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
        assert event.interrupted
    finally:
        capture_task.cancel()
        await asyncio.gather(capture_task, return_exceptions=True)


@pytest.mark.parametrize("wait_playback_start", [True])
async def test_cancelled_held_capture_releases_wrapper_and_still_clears(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    leaf, room = sink
    output = _PassthroughWrapper(next_in_chain=leaf)
    await output.capture_frame(_frame())
    output.flush()
    _started(leaf)

    capture_task = asyncio.create_task(output.capture_frame(_frame()))
    await asyncio.sleep(0)
    capture_task.cancel()
    await asyncio.gather(capture_task, return_exceptions=True)
    output.flush()
    output.clear_buffer()
    await asyncio.sleep(0)
    # the earlier segment is still cleared
    assert _clear_rpc_count(room) == 1
    assert room.local_participant.stream_bytes.await_count == 1

    _finish(leaf, interrupted=True)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert event.interrupted
    assert leaf._pending_playback_count == 0

    await output.capture_frame(_frame())
    output.flush()
    _started(leaf)
    _finish(leaf)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert not event.interrupted


@pytest.mark.parametrize("wait_playback_start", [True])
@pytest.mark.parametrize("playback_start_timeout", [None])
async def test_segments_are_not_held_without_playback_start_timeout(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    await output.capture_frame(_frame())
    output.flush()
    await asyncio.wait_for(output.capture_frame(_frame()), timeout=1.0)
    output.flush()
    assert room.local_participant.stream_bytes.await_count == 2
    assert output._pending_playback_count == 2
    _finish(output)
    _finish(output)


@pytest.mark.parametrize("wait_playback_start", [True])
async def test_playback_started_before_flush_does_not_arm(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    await output.capture_frame(_frame())
    _started(output)
    output.flush()

    assert output._playback_start_atask is None
    await asyncio.sleep(6.0)
    assert _clear_rpc_count(room) == 0
    _finish(output)


@pytest.mark.parametrize("wait_playback_start", [True])
@pytest.mark.parametrize("clear_buffer_timeout", [2.0, None])
async def test_clear_before_flush_does_not_arm(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    await output.capture_frame(_frame())
    output.clear_buffer()
    output.flush()

    assert output._playback_start_atask is None
    await asyncio.sleep(6.0)
    assert _clear_rpc_count(room) == 1
    if output._pending_playback_count:
        _finish(output, interrupted=True)


@pytest.mark.parametrize("wait_playback_start", [True])
async def test_playback_started_before_timeout_keeps_normal_path(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    on_finish = MagicMock()
    output.on("playback_finished", on_finish)

    await output.capture_frame(_frame())
    output.flush()
    await asyncio.sleep(2.0)
    _started(output)

    await asyncio.sleep(20.0)
    on_finish.assert_not_called()
    assert _clear_rpc_count(room) == 0

    _finish(output)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert not event.interrupted


@pytest.mark.parametrize("wait_playback_start", [True])
async def test_playback_finished_without_start_disarms_the_timer(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink

    # the avatar ends the segment without ever reporting a start
    await output.capture_frame(_frame())
    output.flush()
    assert output._playback_start_atask is not None
    _finish(output)
    assert output._playback_start_atask is None

    # the next segment gets a full deadline of its own
    await output.capture_frame(_frame())
    output.flush()
    await asyncio.sleep(4.0)
    assert _clear_rpc_count(room) == 0
    await asyncio.sleep(1.5)
    assert _clear_rpc_count(room) == 1

    await asyncio.sleep(2.5)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert event.interrupted


@pytest.mark.parametrize("wait_playback_start", [True])
async def test_playback_start_timeout_fires_while_detached(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    await output.capture_frame(_frame())
    output.on_detached()
    for _ in range(3):
        await output.capture_frame(_frame())
    output.flush()

    await asyncio.sleep(4.0)
    assert _clear_rpc_count(room) == 0
    await asyncio.sleep(1.5)
    assert _clear_rpc_count(room) == 1
    _finish(output, interrupted=True)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert event.interrupted


@pytest.mark.parametrize("wait_playback_start", [True])
async def test_reattaching_audio_does_not_reset_the_playback_start_timeout(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    await output.capture_frame(_frame())
    output.flush()

    await asyncio.sleep(2.0)
    output.on_detached()
    output.on_attached()

    await asyncio.sleep(2.5)
    assert _clear_rpc_count(room) == 0
    await asyncio.sleep(1.5)
    assert _clear_rpc_count(room) == 1
    _finish(output, interrupted=True)


@pytest.mark.parametrize("wait_playback_start", [True])
async def test_reattaching_after_playback_started_does_not_arm_a_timer(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    await output.capture_frame(_frame())
    output.flush()
    _started(output)

    output.on_detached()
    output.on_attached()
    await asyncio.sleep(6.0)
    assert _clear_rpc_count(room) == 0
    _finish(output)


@pytest.mark.parametrize("wait_playback_start", [True])
@pytest.mark.parametrize("playback_start_timeout", [None])
async def test_playback_start_timeout_disabled(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    await output.capture_frame(_frame())
    output.flush()

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(output.wait_for_playout(), timeout=60.0)
    assert output._pending_playback_count == 1
    assert _clear_rpc_count(room) == 0
    _finish(output)


@pytest.mark.parametrize("playback_start_timeout", [1.0])
async def test_playback_start_timeout_ignored_without_wait_playback_start(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    on_started = MagicMock()
    output.on("playback_started", on_started)
    await output.capture_frame(_frame())
    output.flush()
    on_started.assert_called_once()

    await asyncio.sleep(5.0)
    assert output._pending_playback_count == 1
    assert _clear_rpc_count(room) == 0
    _finish(output)


def test_playback_start_timeout_is_off_by_default() -> None:
    room = MagicMock()
    room.isconnected.return_value = False
    output = ds.DataStreamAudioOutput(room, destination_identity="avatar", wait_playback_start=True)
    assert output._playback_start_timeout is None


# -- DataStreamAudioReceiver: a lost stream trailer must not wedge later segments; a new stream
# header, clear_buffer or an idle timeout ends the owed segment

SAMPLE_RATE = 24000
FRAME_MS = 10
CHUNK = b"\x00\x00" * int(SAMPLE_RATE * FRAME_MS / 1000)  # exactly one 10 ms frame
SENDER = "agent"


class _FakeReader:
    """Stands in for rtc.ByteStreamReader; close() is the stream trailer."""

    def __init__(self, stream_id: str) -> None:
        self.info = SimpleNamespace(
            stream_id=stream_id,
            attributes={"sample_rate": str(SAMPLE_RATE), "num_channels": "1"},
        )
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item

    def push(self, data: bytes) -> None:
        self._queue.put_nowait(data)

    def close(self) -> None:
        self._queue.put_nowait(None)


async def _start_receiver():
    room = MagicMock()
    handlers: dict = {}
    room.register_byte_stream_handler.side_effect = lambda topic, h: handlers.__setitem__(topic, h)
    room.local_participant._rpc_handlers = {}
    rpc_methods: dict = {}
    room.local_participant.register_rpc_method.side_effect = lambda name, h: (
        rpc_methods.__setitem__(name, h)
    )
    sender = SimpleNamespace(identity=SENDER)
    with patch.object(ds.utils, "wait_for_participant", AsyncMock(return_value=sender)):
        receiver = ds.DataStreamAudioReceiver(room, sender_identity=SENDER, frame_size_ms=FRAME_MS)
        await receiver.start()
    return receiver, handlers[ds.AUDIO_STREAM_TOPIC], rpc_methods[ds.RPC_CLEAR_BUFFER]


async def _next(receiver, timeout: float = 1.0):
    return await asyncio.wait_for(receiver.__anext__(), timeout)


async def test_lost_trailer_is_recovered_by_the_next_stream():
    receiver, on_stream, _clear = await _start_receiver()
    try:
        first = _FakeReader("s1")
        on_stream(first, SENDER)
        first.push(CHUNK)
        assert isinstance(await _next(receiver), rtc.AudioFrame)
        # first.close() never happens: the trailer was lost.

        second = _FakeReader("s2")
        on_stream(second, SENDER)
        # The first segment is ended so the second one can be read.
        assert isinstance(await _next(receiver), AudioSegmentEnd)

        second.push(CHUNK)
        assert isinstance(await _next(receiver), rtc.AudioFrame)
        second.close()
        assert isinstance(await _next(receiver), AudioSegmentEnd)
    finally:
        await receiver.aclose()


async def test_clear_buffer_ends_the_segment_without_waiting_for_the_trailer():
    """The cleared segment is discarded anyway, so it ends at once even if its trailer is lost."""
    receiver, on_stream, clear = await _start_receiver()
    try:
        first = _FakeReader("s1")
        on_stream(first, SENDER)
        first.push(CHUNK)
        assert isinstance(await _next(receiver), rtc.AudioFrame)

        # interruption: clear_buffer lands, then the stream's trailer is lost
        assert clear(SimpleNamespace(caller_identity=SENDER)) == "ok"
        assert isinstance(await _next(receiver), AudioSegmentEnd)

        # the receiver is ready for the next utterance
        second = _FakeReader("s2")
        on_stream(second, SENDER)
        second.push(CHUNK)
        assert isinstance(await _next(receiver), rtc.AudioFrame)
        second.close()
        assert isinstance(await _next(receiver), AudioSegmentEnd)
    finally:
        await receiver.aclose()


async def test_clear_buffer_with_a_healthy_trailer_still_ends_one_segment():
    """A trailer that arrives after clear_buffer does not end a second segment."""
    receiver, on_stream, clear = await _start_receiver()
    try:
        first = _FakeReader("s1")
        on_stream(first, SENDER)
        first.push(CHUNK)
        assert isinstance(await _next(receiver), rtc.AudioFrame)

        assert clear(SimpleNamespace(caller_identity=SENDER)) == "ok"
        first.close()  # healthy interruption: the trailer still arrives
        assert isinstance(await _next(receiver), AudioSegmentEnd)

        second = _FakeReader("s2")
        on_stream(second, SENDER)
        second.push(CHUNK)
        assert isinstance(await _next(receiver), rtc.AudioFrame)
        second.close()
        assert isinstance(await _next(receiver), AudioSegmentEnd)
    finally:
        await receiver.aclose()


async def test_last_stream_lost_trailer_is_recovered_by_idle_timeout():
    """An open reader silent for STREAM_IDLE_TIMEOUT while a segment is owed is ended anyway."""
    receiver, on_stream, _clear = await _start_receiver()
    try:
        first = _FakeReader("s1")
        on_stream(first, SENDER)
        first.push(CHUNK)
        assert isinstance(await _next(receiver), rtc.AudioFrame)
        # trailer lost, and no next stream arrives.
        assert isinstance(
            await _next(receiver, timeout=ds.STREAM_IDLE_TIMEOUT + 1), AudioSegmentEnd
        )

        # the receiver is not wedged: a later utterance is read normally.
        second = _FakeReader("s2")
        on_stream(second, SENDER)
        second.push(CHUNK)
        assert isinstance(await _next(receiver), rtc.AudioFrame)
        second.close()
        assert isinstance(await _next(receiver), AudioSegmentEnd)
    finally:
        await receiver.aclose()


async def test_queued_trailer_still_wins_over_the_superseded_signal():
    """A trailer already queued ends the segment normally, flushing its partial frame."""
    receiver, on_stream, _clear = await _start_receiver()
    try:
        first = _FakeReader("s1")
        on_stream(first, SENDER)
        # a partial (half) frame that only a normal flush would emit
        first.push(CHUNK[: len(CHUNK) // 2])
        first.close()
        second = _FakeReader("s2")
        on_stream(second, SENDER)

        frame = await _next(receiver)
        assert isinstance(frame, rtc.AudioFrame)
        assert isinstance(await _next(receiver), AudioSegmentEnd)

        second.push(CHUNK)
        assert isinstance(await _next(receiver), rtc.AudioFrame)
        second.close()
        assert isinstance(await _next(receiver), AudioSegmentEnd)
    finally:
        await receiver.aclose()
