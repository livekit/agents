import pytest

from livekit.agents.utils.http_server import HttpServer

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_repeated_start_preserves_runner() -> None:
    server = HttpServer("127.0.0.1", 0)
    await server.start()
    runner = server._runner
    try:
        with pytest.raises(RuntimeError, match="already started"):
            await server.start()
        assert server._runner is runner
    finally:
        await server.aclose()
    assert server._runner is None
