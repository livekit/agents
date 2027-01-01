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
async def sink(
    monkeypatch: pytest.MonkeyPatch,
    clear_buffer_timeout: float | None,
) -> AsyncIterator[tuple[ds.DataStreamAudioOutput, MagicMock]]:
    room = MagicMock()
    room.isconnected.return_value = True
    room.remote_participants = {"avatar": MagicMock()}
    room.local_participant._rpc_handlers = {}
    room.local_participant.perform_rpc = AsyncMock(return_value="")
    writer = MagicMock(spec=rtc.ByteStreamWriter)
    writer.write = AsyncMock()
    writer.aclose = AsyncMock()
    room.local_participant.stream_bytes = AsyncMock(return_value=writer)
    monkeypatch.setattr(ds.utils, "wait_for_participant", AsyncMock())

    output = ds.DataStreamAudioOutput(
        room, destination_identity="avatar", clear_buffer_timeout=clear_buffer_timeout
    )
    await output._start_task()
    try:
        yield output, room
    finally:
        await asyncio.gather(*output._tasks)
        ds.DataStreamAudioOutput._playback_finished_handlers.pop("avatar", None)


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
        self._queue: asyncio.Queue[bytes | rtc.StreamError | None] = asyncio.Queue()
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self) -> bytes:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        if isinstance(item, rtc.StreamError):
            raise item
        return item

    def push(self, data: bytes) -> None:
        self._queue.put_nowait(data)

    def abort(self) -> None:
        self._queue.put_nowait(rtc.StreamError("stream aborted"))

    def close(self) -> None:
        self.closed = True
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


async def test_lost_trailer_with_both_streams_already_queued():
    """A second header can arrive before the receive task selects the first reader."""
    receiver, on_stream, _clear = await _start_receiver()
    try:
        first = _FakeReader("s1")
        on_stream(first, SENDER)
        first.push(CHUNK)
        # No trailer, and no yield to the receive loop before the next header.
        second = _FakeReader("s2")
        on_stream(second, SENDER)
        second.push(CHUNK)
        second.close()

        assert isinstance(await _next(receiver), rtc.AudioFrame)
        assert await _next(receiver) == AudioSegmentEnd()
        assert first.closed
        assert isinstance(await _next(receiver), rtc.AudioFrame)
        assert await _next(receiver) == AudioSegmentEnd()
    finally:
        await receiver.aclose()


@pytest.mark.parametrize("active", [False, True])
async def test_clear_buffer_discards_queued_readers_before_the_next_reply(active: bool):
    receiver, on_stream, clear = await _start_receiver()
    try:
        first = _FakeReader("s1")
        on_stream(first, SENDER)
        first.push(CHUNK)
        if active:
            assert isinstance(await _next(receiver), rtc.AudioFrame)
        second = _FakeReader("s2")
        on_stream(second, SENDER)
        second.push(CHUNK)

        # Both headers reached the receiver before the interrupt. Neither trailer did.
        assert clear(SimpleNamespace(caller_identity=SENDER)) == "ok"
        assert clear(SimpleNamespace(caller_identity=SENDER)) == "ok"
        second.push(CHUNK)
        fresh = _FakeReader("s3")
        on_stream(fresh, SENDER)
        fresh.push(b"\x01" * len(CHUNK))
        fresh.close()

        assert await _next(receiver) == AudioSegmentEnd(interrupted=True)
        assert await _next(receiver) == AudioSegmentEnd(interrupted=True)
        frame = await _next(receiver)
        assert isinstance(frame, rtc.AudioFrame)
        assert bytes(frame.data) == b"\x01" * len(CHUNK)
        assert await _next(receiver) == AudioSegmentEnd()
        assert first.closed and second.closed
    finally:
        await receiver.aclose()


@pytest.mark.parametrize("active", [False, True])
async def test_new_header_does_not_drop_delayed_audio_from_the_previous_stream(active: bool):
    """RTC can deliver reader chunks after it has dispatched both stream headers."""
    receiver, on_stream, _clear = await _start_receiver()
    try:
        first = _FakeReader("s1")
        on_stream(first, SENDER)
        if active:
            first.push(CHUNK)
            assert isinstance(await _next(receiver), rtc.AudioFrame)

        second = _FakeReader("s2")
        on_stream(second, SENDER)
        second.push(b"\x02" * len(CHUNK))
        second.close()

        # The first reader is healthy. Each chunk arrives before the idle deadline,
        # even though together they take longer than one grace period.
        for _ in range(2):
            await asyncio.sleep(0.15)
            first.push(CHUNK)
        first.close()

        for _ in range(2):
            frame = await _next(receiver)
            assert isinstance(frame, rtc.AudioFrame)
            assert bytes(frame.data) == CHUNK
        assert await _next(receiver) == AudioSegmentEnd()
        frame = await _next(receiver)
        assert isinstance(frame, rtc.AudioFrame)
        assert bytes(frame.data) == b"\x02" * len(CHUNK)
        assert await _next(receiver) == AudioSegmentEnd()
    finally:
        await receiver.aclose()


async def test_clear_does_not_wait_for_a_superseded_reader_to_go_idle():
    receiver, on_stream, clear = await _start_receiver()
    try:
        on_stream(_FakeReader("s1"), SENDER)
        on_stream(_FakeReader("s2"), SENDER)
        await asyncio.sleep(0.01)
        assert clear(SimpleNamespace(caller_identity=SENDER)) == "ok"
        fresh = _FakeReader("s3")
        on_stream(fresh, SENDER)
        fresh.push(CHUNK)
        fresh.close()

        assert await _next(receiver, timeout=0.05) == AudioSegmentEnd(interrupted=True)
        assert await _next(receiver, timeout=0.05) == AudioSegmentEnd(interrupted=True)
        assert isinstance(await _next(receiver, timeout=0.05), rtc.AudioFrame)
        assert await _next(receiver, timeout=0.05) == AudioSegmentEnd()
    finally:
        await receiver.aclose()


async def test_aborted_stream_ends_only_its_own_segment():
    receiver, on_stream, _clear = await _start_receiver()
    try:
        first = _FakeReader("s1")
        on_stream(first, SENDER)
        first.push(CHUNK[: len(CHUNK) // 2])
        first.abort()
        frame = await _next(receiver)
        assert isinstance(frame, rtc.AudioFrame)
        assert frame.samples_per_channel == len(CHUNK) // 4
        assert await _next(receiver) == AudioSegmentEnd()

        second = _FakeReader("s2")
        on_stream(second, SENDER)
        second.push(CHUNK)
        second.close()
        assert isinstance(await _next(receiver), rtc.AudioFrame)
        assert await _next(receiver) == AudioSegmentEnd()
    finally:
        await receiver.aclose()


async def test_receiver_closes_unconsumed_readers():
    receiver, on_stream, _clear = await _start_receiver()
    rejected, active, queued = _FakeReader("other"), _FakeReader("s1"), _FakeReader("s2")
    try:
        on_stream(rejected, "other")
        on_stream(active, SENDER)
        active.push(CHUNK)
        assert isinstance(await _next(receiver), rtc.AudioFrame)
        on_stream(queued, SENDER)
    finally:
        await receiver.aclose()

    assert rejected.closed and active.closed and queued.closed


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


def _disconnected(room: MagicMock, identity: str) -> None:
    participant = MagicMock(spec=rtc.RemoteParticipant)
    participant.identity = identity
    for call in room.on.call_args_list:
        if call.args[0] == "participant_disconnected":
            call.args[1](participant)


def _leave(room: MagicMock, identity: str) -> None:
    # like rtc.Room, drop the participant before emitting participant_disconnected
    room.remote_participants.pop(identity, None)
    _disconnected(room, identity)


async def test_avatar_leave_finishes_flushed_segments_and_next_reply_plays_after_rejoin(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    leaf, room = sink
    output = _PassthroughWrapper(next_in_chain=leaf)
    for _ in range(2):
        await output.capture_frame(_frame())
        output.flush()

    _leave(room, "user")
    assert output._pending_playback_count == 2
    _leave(room, "avatar")
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert event.interrupted
    assert event.playback_position == pytest.approx(0.01)
    assert leaf._pending_playback_count == output._pending_playback_count == 0

    # the avatar rejoins with the same identity and the next reply finishes normally
    room.remote_participants["avatar"] = MagicMock()
    await output.capture_frame(_frame())
    output.flush()
    await asyncio.sleep(3.0)
    assert output._pending_playback_count == 1
    _finish(leaf)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert not event.interrupted


async def test_avatar_leave_mid_segment_finishes_it_at_flush(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    leaf, room = sink
    output = _PassthroughWrapper(next_in_chain=leaf)
    await output.capture_frame(_frame())

    _leave(room, "avatar")
    assert output._pending_playback_count == 1
    # the rest of the reply stays on the same stream, no second playback_started
    await output.capture_frame(_frame())
    assert room.local_participant.stream_bytes.await_count == 1
    output.flush()
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert event.interrupted
    assert event.playback_position == pytest.approx(0.02)


async def test_avatar_leave_during_first_capture_releases_synchronizer(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
    caplog: pytest.LogCaptureFixture,
) -> None:
    leaf, room = sink
    sync = TranscriptSynchronizer(next_in_chain_audio=leaf, next_in_chain_text=FakeTextOutput())
    output = sync.audio_output
    entered = asyncio.Event()
    gate = asyncio.Event()
    writer = room.local_participant.stream_bytes.return_value

    async def stream_bytes(**_kwargs: object) -> MagicMock:
        entered.set()
        await gate.wait()
        return writer

    room.local_participant.stream_bytes.side_effect = stream_bytes
    # the leaf counted the segment, the synchronizer hasn't yet
    capture_task = asyncio.create_task(output.capture_frame(_frame()))
    try:
        await entered.wait()
        _leave(room, "avatar")
        gate.set()
        await capture_task
        output.flush()
        event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
        assert event.interrupted
        assert leaf._pending_playback_count == output._pending_playback_count == 0
        # finished after the synchronizer's own flush(), so it rotates the segment once
        assert "rotate_segment called while previous segment" not in caplog.text
    finally:
        gate.set()
        await asyncio.gather(capture_task, *leaf._tasks, return_exceptions=True)
        await sync.aclose()


async def test_clear_fallback_before_flush_finishes_open_segment_once(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
    caplog: pytest.LogCaptureFixture,
) -> None:
    output, room = sink
    room.local_participant.perform_rpc.side_effect = RuntimeError("avatar gone")
    await output.capture_frame(_frame())
    _leave(room, "avatar")
    output.clear_buffer()
    await asyncio.gather(*output._tasks)
    assert output._pending_playback_count == 0

    output.flush()
    room.remote_participants["avatar"] = MagicMock()
    await output.capture_frame(_frame())
    output.flush()
    await asyncio.sleep(3.0)
    assert output._pending_playback_count == 1
    assert "called more times" not in caplog.text
    _finish(output)
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert not event.interrupted


async def test_reply_captured_while_the_avatar_is_gone_finishes_at_flush(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    _leave(room, "avatar")

    await output.capture_frame(_frame())
    output.flush()
    event = await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)
    assert event.interrupted


async def test_late_leave_after_rejoin_keeps_playout_pending(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock],
) -> None:
    output, room = sink
    await output.capture_frame(_frame())
    output.flush()

    # the old session's disconnect arrives after the avatar rejoined with the same identity
    _disconnected(room, "avatar")
    await asyncio.sleep(3.0)
    assert output._pending_playback_count == 1
    _finish(output)
    await asyncio.wait_for(output.wait_for_playout(), timeout=1.0)


async def test_flush_close_failure_is_handled(
    sink: tuple[ds.DataStreamAudioOutput, MagicMock], caplog: pytest.LogCaptureFixture
) -> None:
    output, room = sink
    writer = room.local_participant.stream_bytes.return_value
    writer.aclose.side_effect = rtc.StreamError("handle not found")

    await output.capture_frame(_frame())
    output.flush()
    await asyncio.gather(*output._tasks)
    writer.aclose.assert_awaited_once()
    assert "failed to close the avatar audio stream" in caplog.text
