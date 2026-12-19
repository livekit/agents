import asyncio

import pytest

from livekit.agents.utils import aio

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


async def test_interval_zero_origin() -> None:
    loop = asyncio.get_running_loop()
    ticker = aio.interval(1.0)
    started = loop.time()
    assert await ticker.tick() == 0
    assert await ticker.tick() == 1
    assert loop.time() - started >= 1.0
    ticker.reset()
    assert await ticker.tick() == 1
    assert await ticker.tick() == 2
