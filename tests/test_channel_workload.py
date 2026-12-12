import asyncio

import pytest

from livekit.agents.utils.aio import Chan, ChanClosed

from .channel_workload import workload

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("capacity", [1, 4, 16])
async def test_workload_invariants(capacity):
    report = await workload(capacity, 100, 7)
    assert report["high_water"] <= capacity
    assert report["pending_tasks"] == 0


async def test_cancelled_sender_not_delivered_and_close_unblocks():
    channel = Chan[int](maxsize=1)
    channel.send_nowait(1)
    started = asyncio.Event()

    async def send(value):
        started.set()
        await channel.send(value)

    task = asyncio.create_task(send(2))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    started.clear()
    task = asyncio.create_task(send(3))
    await started.wait()
    channel.close()
    with pytest.raises(ChanClosed):
        await task
    assert channel.recv_nowait() == 1
    with pytest.raises(ChanClosed):
        await channel.recv()
