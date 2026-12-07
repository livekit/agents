import asyncio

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
