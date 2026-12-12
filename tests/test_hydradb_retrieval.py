import asyncio
import json

import pytest
from aiohttp import ClientSession, web

from livekit.agents.voice.hydradb_retrieval import HydraDBRetriever

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_native_hydradb_http_contract():
    requests = []

    async def query(request):
        requests.append((request.headers.get("Authorization"), await request.json()))
        return web.json_response(
            {
                "columns": ["id", "text", "source_id"],
                "rows": [
                    [
                        {"type": "vertex_id", "value": 2},
                        {"type": "string", "value": "support"},
                        {"type": "string", "value": "kb-2"},
                    ]
                ],
                "read_epoch": 10,
                "next_cursor": None,
            }
        )

    app = web.Application()
    app.router.add_post("/v1/graphs/default/query", query)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        async with ClientSession() as session:
            adapter = HydraDBRetriever(
                session,
                endpoint=f"http://127.0.0.1:{port}",
                token="fake-token",
                namespace="default",
                graph_id="default",
                cell_id="cell-0",
                allow_local_http=True,
            )
            result = await adapter.retrieve(1, timeout=2)
            assert result.status == "ok"
            assert result.source_ids == ("kb-2",)
            assert result.read_epoch == 10
            assert json.loads(result.context)[0]["id"] == 2
            assert requests[0][0] == "Bearer fake-token"
            payload = requests[0][1]
            assert payload["parameters"] == {"seed": 1}
            assert payload["cell_id"] == "cell-0"
            assert (await adapter.retrieve(1, max_context_bytes=2)).status == "empty"
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_tls_required_and_limits_validated():
    async with ClientSession() as session:
        args = {
            "token": "fake",
            "namespace": "default",
            "graph_id": "default",
            "cell_id": "cell-0",
        }
        with pytest.raises(ValueError, match="HTTPS"):
            HydraDBRetriever(session, endpoint="http://example.org", **args)
        adapter = HydraDBRetriever(session, endpoint="https://example.org", **args)
        with pytest.raises(ValueError):
            await adapter.retrieve(1, hops=4)


@pytest.mark.asyncio
async def test_hydradb_timeout_and_caller_cancellation():
    entered = asyncio.Event()

    class ResponseContext:
        async def __aenter__(self):
            entered.set()
            await asyncio.Event().wait()

        async def __aexit__(self, *args):
            pass

    class Session:
        def post(self, *args, **kwargs):
            return ResponseContext()

    adapter = HydraDBRetriever(
        Session(),
        endpoint="https://example.org",
        token="fake",
        namespace="default",
        graph_id="default",
        cell_id="cell-0",
    )
    assert (await adapter.retrieve(1, timeout=0.01)).status == "timeout"
    entered.clear()
    task = asyncio.create_task(adapter.retrieve(1, timeout=10))
    await asyncio.wait_for(entered.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def _retriever(session, **overrides):
    args = {
        "endpoint": "https://example.org",
        "token": "fake",
        "namespace": "default",
        "graph_id": "default",
        "cell_id": "cell-0",
    }
    args.update(overrides)
    return HydraDBRetriever(session, **args)


def test_nested_namespaces_and_dotted_routing_ids_are_accepted():
    adapter = _retriever(
        None, namespace="acme/helpdesk", graph_id="knowledge.v2", cell_id="cell.prod"
    )
    assert adapter._headers["X-Graph-Namespace"] == "acme/helpdesk"
    assert adapter._url == "https://example.org/v1/graphs/knowledge.v2/query"
    assert adapter._cell == "cell.prod"
    _retriever(None, namespace="/".join("abcdefgh"))


@pytest.mark.parametrize(
    "overrides",
    [
        {"namespace": "/".join("abcdefghi")},
        {"namespace": "a//b"},
        {"namespace": "a/../b"},
        {"namespace": "a/b\r\nX-Evil: 1"},
        {"graph_id": ".."},
        {"graph_id": "."},
        {"graph_id": "a/b"},
        {"cell_id": "a/b"},
        {"cell_id": ""},
    ],
)
def test_unsafe_routing_configuration_is_rejected(overrides):
    with pytest.raises(ValueError, match="routing"):
        _retriever(None, **overrides)


class _Content:
    def __init__(self, body: bytes) -> None:
        self._body = body

    async def iter_chunked(self, size):
        yield self._body


class _Response:
    def __init__(self, status: int, body: bytes = b"") -> None:
        self.status = status
        self.content = _Content(body)


@pytest.mark.asyncio
async def test_unsigned_64_bit_entity_ids_are_sent_unchanged():
    sent = []

    class ResponseContext:
        async def __aenter__(self):
            return _Response(200, b'{"columns":["id","text","source_id"],"rows":[]}')

        async def __aexit__(self, *args):
            pass

    class Session:
        def post(self, url, **kwargs):
            sent.append(kwargs["json"]["parameters"])
            return ResponseContext()

    adapter = _retriever(Session())
    assert (await adapter.retrieve(2**64 - 1)).status == "empty"
    assert sent == [{"seed": 2**64 - 1}]
    with pytest.raises(ValueError, match="unsigned 64-bit"):
        await adapter.retrieve(2**64)
    with pytest.raises(ValueError, match="unsigned 64-bit"):
        await adapter.retrieve(-1)


@pytest.mark.asyncio
async def test_cancellation_wins_when_response_is_released_in_the_same_loop_turn():
    entered = asyncio.Event()
    release = asyncio.Event()

    class ResponseContext:
        async def __aenter__(self):
            entered.set()
            await release.wait()
            return _Response(503)

        async def __aexit__(self, *args):
            pass

    class Session:
        def post(self, *args, **kwargs):
            return ResponseContext()

    task = asyncio.create_task(_retriever(Session()).retrieve(1, timeout=10))
    await asyncio.wait_for(entered.wait(), timeout=1)
    release.set()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
