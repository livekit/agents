import asyncio

import pytest

from livekit.agents.utils import aio

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]


async def test_interval_rejects_overlapping_ticks_and_recovers_after_cancellation() -> None:
    ticker = aio.interval(60.0)
    assert await ticker.tick() == 0
    pending = asyncio.create_task(ticker.tick())
    try:
        await asyncio.sleep(0)
        assert not pending.done()
        with pytest.raises(RuntimeError, match="already in progress"):
            await asyncio.wait_for(ticker.tick(), timeout=0.1)
        assert not pending.done()
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)

    ticker.reset()
    assert await asyncio.wait_for(ticker.tick(), timeout=0.1) == 0
