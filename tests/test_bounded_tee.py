import asyncio
from contextvars import ContextVar

import pytest

from livekit.agents.utils.aio.bounded_tee import BoundedTee

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_bounded_tee_backpressure_and_peer_close():
    async def source():
        for n in range(4):
            yield n

    async with BoundedTee(source(), max_buffered_items=1) as tee:
        assert await anext(tee[0]) == 0
        waiting = asyncio.create_task(anext(tee[0]))
        try:
            await asyncio.sleep(0)
            assert not waiting.done()
            assert await anext(tee[1]) == 0
            assert await asyncio.wait_for(waiting, 1) == 1
            await tee[1].aclose()
            assert [x async for x in tee[0]] == [2, 3]
        finally:
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)


@pytest.mark.asyncio
async def test_bounded_tee_propagates_failure():
    async def source():
        yield 1
        raise ValueError("upstream")

    async with BoundedTee(source(), max_buffered_items=1) as tee:
        assert await anext(tee[0]) == await anext(tee[1]) == 1
        for peer in (tee[0], tee[1]):
            with pytest.raises(ValueError, match="upstream"):
                await anext(peer)


@pytest.mark.asyncio
async def test_bounded_tee_propagates_source_cancellation():
    async def source():
        yield 1
        future = asyncio.get_running_loop().create_future()
        future.cancel()
        await future

    async with BoundedTee(source(), max_buffered_items=1) as tee:
        assert await anext(tee[0]) == await anext(tee[1]) == 1
        for peer in (tee[0], tee[1]):
            with pytest.raises(asyncio.CancelledError):
                await anext(peer)


@pytest.mark.asyncio
@pytest.mark.parametrize("early_close", [False, True])
async def test_bounded_tee_preserves_source_context(early_close):
    label = ContextVar("label", default="default")
    finalized = []

    async def source():
        token = label.set("stream")
        try:
            yield label.get()
            yield label.get()
        finally:
            label.reset(token)
            finalized.append(label.get())

    async with BoundedTee(source(), n=1, max_buffered_items=1) as tee:
        assert await anext(tee[0]) == "stream"
        if not early_close:
            assert [x async for x in tee[0]] == ["stream"]
    assert finalized == ["default"]
    assert label.get() == "default"


@pytest.mark.asyncio
async def test_bounded_tee_concurrent_close_with_waiting_reader():
    finalizing = asyncio.Event()
    release = asyncio.Event()
    finalized = []

    async def source():
        try:
            yield 1
            yield 2
        finally:
            finalizing.set()
            await release.wait()
            finalized.append(True)

    tee = BoundedTee(source(), max_buffered_items=1)
    assert await anext(tee[0]) == 1
    waiting = asyncio.create_task(anext(tee[0]))
    await asyncio.sleep(0)
    first_close = asyncio.create_task(tee.aclose())
    try:
        await asyncio.wait_for(finalizing.wait(), 1)
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(waiting, 1)
        second_close = asyncio.create_task(tee.aclose())
        await asyncio.sleep(0)
        assert not first_close.done()
        assert not second_close.done()
        release.set()
        await asyncio.wait_for(asyncio.gather(first_close, second_close), 1)
        assert finalized == [True]
    finally:
        release.set()
        await tee.aclose()
        await asyncio.gather(waiting, first_close, return_exceptions=True)


@pytest.mark.asyncio
async def test_bounded_tee_close_cancels_inflight_read():
    reading = asyncio.Event()
    finalized = []

    async def source():
        try:
            reading.set()
            await asyncio.Event().wait()
            yield 1
        finally:
            finalized.append(True)

    tee = BoundedTee(source(), n=1, max_buffered_items=1)
    waiting = asyncio.create_task(anext(tee[0]))
    await asyncio.wait_for(reading.wait(), 1)
    await asyncio.wait_for(tee.aclose(), 1)
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(waiting, 1)
    assert finalized == [True]


@pytest.mark.asyncio
async def test_bounded_tee_reports_cancelled_source_cleanup():
    released = False

    class Source:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return 1

        async def aclose(self):
            nonlocal released
            worker = asyncio.get_running_loop().create_future()
            worker.cancel()
            await worker
            released = True

    with pytest.raises(asyncio.CancelledError):
        async with BoundedTee(Source(), max_buffered_items=1) as tee:
            assert await anext(tee[0]) == 1
    assert not released
    with pytest.raises(asyncio.CancelledError):
        await tee.aclose()


@pytest.mark.asyncio
async def test_bounded_tee_read_failure_survives_cancelled_cleanup():
    class Source:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise ValueError("read failed")

        async def aclose(self):
            worker = asyncio.get_running_loop().create_future()
            worker.cancel()
            await worker

    with pytest.raises(ValueError, match="read failed"):
        async with BoundedTee(Source(), n=1, max_buffered_items=1) as tee:
            await anext(tee[0])
    await tee.aclose()
