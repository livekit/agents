import pytest

from livekit.agents.utils.http_server import HttpServer

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_failed_bind_cleans_runner() -> None:
    owner = HttpServer("127.0.0.1", 0)
    await owner.start()
    other = HttpServer("127.0.0.1", owner.port)
    try:
        with pytest.raises(OSError):
            await other.start()
        assert other._runner is None
    finally:
        await other.aclose()
        await owner.aclose()
    await other.start()
    await other.aclose()
