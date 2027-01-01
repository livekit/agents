"""Tests for the public `utils.http_context.open()` helper and for the
inference STT error surface when called outside a job context.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import ssl
import time
import uuid

import aiohttp
import certifi
import pytest
from yarl import URL

from livekit.agents import JobContext, JobExecutorType, JobProcess, inference, ipc, job
from livekit.agents.utils import http_context
from livekit.protocol import agent

pytestmark = [pytest.mark.unit, pytest.mark.concurrent]


async def test_open_yields_working_session_and_closes_on_exit() -> None:
    with pytest.raises(RuntimeError):
        http_context.http_session()

    async with http_context.open() as session:
        assert isinstance(session, aiohttp.ClientSession)
        assert not session.closed
        # http_session() returns the same instance inside the block
        assert http_context.http_session() is session

    assert session.closed
    with pytest.raises(RuntimeError):
        http_context.http_session()


async def test_open_is_reentrant_inner_does_not_close_outer() -> None:
    async with http_context.open() as outer:
        async with http_context.open() as inner:
            # nested open() reuses the outer session — does not create a new one
            assert inner is outer

        # outer session is untouched after inner exits
        assert not outer.closed
        assert http_context.http_session() is outer

    assert outer.closed


async def test_open_isolated_per_task() -> None:
    """Each asyncio.Task gets its own http session context — they don't share."""
    barrier = asyncio.Event()

    async def worker() -> tuple[aiohttp.ClientSession, bool]:
        async with http_context.open() as session:
            await barrier.wait()
            still_open = not session.closed
        return session, still_open

    task_a = asyncio.create_task(worker())
    task_b = asyncio.create_task(worker())
    await asyncio.sleep(0.01)
    barrier.set()

    (sess_a, a_open), (sess_b, b_open) = await asyncio.gather(task_a, task_b)
    assert sess_a is not sess_b
    assert a_open and b_open
    assert sess_a.closed and sess_b.closed


async def test_shared_session_uses_aiohttp_default_timeout() -> None:
    async with http_context.open() as session, aiohttp.ClientSession() as default_session:
        assert session.timeout == default_session.timeout


async def test_http_session_error_message_points_to_helper() -> None:
    with pytest.raises(RuntimeError) as exc_info:
        http_context.http_session()
    msg = str(exc_info.value)
    assert "http_context.open()" in msg


@pytest.fixture(autouse=True)
def _fresh_ssl_context_cache() -> None:
    """Each test builds its context under its own env and verify paths."""
    http_context._ssl_context_for.cache_clear()


def test_ssl_context_is_built_once_per_trust_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every job's session reuses one context instead of parsing the CA bundle again."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    certifi_count = _certifi_cert_count()
    built: list[ssl.SSLContext] = []
    real_create = ssl.create_default_context

    def _counting(*args: object, **kwargs: object) -> ssl.SSLContext:
        built.append(real_create(*args, **kwargs))  # type: ignore[arg-type]
        return built[-1]

    monkeypatch.setattr(ssl, "create_default_context", _counting)

    system_ctx = http_context._create_ssl_context()
    assert http_context._create_ssl_context() is system_ctx
    assert len(built) == 1

    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    certifi_ctx = http_context._create_ssl_context()
    assert certifi_ctx is not system_ctx
    assert certifi_ctx.cert_store_stats()["x509"] == certifi_count
    assert http_context._create_ssl_context() is certifi_ctx
    assert len(built) == 2


def _certifi_cert_count() -> int:
    ctx = ssl.create_default_context(cafile=certifi.where())
    return ctx.cert_store_stats()["x509"]


def test_ssl_context_honors_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """SSL_CERT_FILE / SSL_CERT_DIR take precedence over the system store."""
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    ctx = http_context._create_ssl_context()
    assert ctx.cert_store_stats()["x509"] == _certifi_cert_count()


@pytest.mark.parametrize("cert_file", [None, certifi.where()])
def test_ssl_context_offers_http11_alpn(
    monkeypatch: pytest.MonkeyPatch, cert_file: str | None
) -> None:
    """The context offers ALPN http/1.1, as aiohttp's default context does."""
    if cert_file:
        monkeypatch.setenv("SSL_CERT_FILE", cert_file)
    else:
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    offered: list[list[str]] = []
    real_set = ssl.SSLContext.set_alpn_protocols

    def _spy(self: ssl.SSLContext, protocols: list[str]) -> None:
        offered.append(list(protocols))
        real_set(self, protocols)

    monkeypatch.setattr(ssl.SSLContext, "set_alpn_protocols", _spy)

    http_context._create_ssl_context()
    assert offered == [["http/1.1"]]


def test_ssl_context_falls_back_to_certifi_without_system_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the host has no resolvable system trust store, certifi is loaded.

    Asserts on the actual ``load_verify_locations(certifi.where())`` call, not
    cert counts: ``create_default_context()`` loads OpenSSL's compiled-in roots
    at the C level regardless of the ``get_default_verify_paths`` monkeypatch,
    so a count check would pass on a host with a system store even if the
    certifi branch never ran.
    """
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setattr(
        ssl,
        "get_default_verify_paths",
        lambda: ssl.DefaultVerifyPaths(
            cafile="/nonexistent/cert.pem",
            capath="/nonexistent/certs",
            openssl_cafile_env="SSL_CERT_FILE",
            openssl_cafile="/nonexistent/cert.pem",
            openssl_capath_env="SSL_CERT_DIR",
            openssl_capath="/nonexistent/certs",
        ),
    )

    loaded_cafiles: list[str | None] = []
    real_load = ssl.SSLContext.load_verify_locations

    def _spy(self: ssl.SSLContext, *args: object, **kwargs: object) -> object:
        loaded_cafiles.append(kwargs.get("cafile"))  # type: ignore[arg-type]
        return real_load(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", _spy)

    http_context._create_ssl_context()
    assert certifi.where() in loaded_cafiles


def test_ssl_context_uses_system_store_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resolvable system store is used as-is, without forcing certifi in."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)

    if not http_context._has_system_trust_store():
        pytest.skip("host has no system trust store to exercise this path")

    ctx = http_context._create_ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED


def test_set_default_cert_env_sets_var_without_system_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no env override and no system store, SSL_CERT_FILE is set to certifi."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setattr(http_context, "_has_system_trust_store", lambda: False)

    http_context._set_default_cert_env()
    assert os.environ.get("SSL_CERT_FILE") == certifi.where()


def test_set_default_cert_env_noop_with_system_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A resolvable system store is left alone — SSL_CERT_FILE stays unset."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setattr(http_context, "_has_system_trust_store", lambda: True)

    http_context._set_default_cert_env()
    assert "SSL_CERT_FILE" not in os.environ


def test_set_default_cert_env_respects_existing_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit SSL_CERT_FILE is never overwritten, even with no system store."""
    monkeypatch.setenv("SSL_CERT_FILE", "/custom/bundle.pem")
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setattr(http_context, "_has_system_trust_store", lambda: False)

    http_context._set_default_cert_env()
    assert os.environ["SSL_CERT_FILE"] == "/custom/bundle.pem"


async def test_inference_stt_surfaces_real_error_outside_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: previously, calling `inference.STT().stream()` outside a job
    context raised `AttributeError: 'SpeechStream' object has no attribute
    '_session'` from a background task — masking the real "no http context" error.

    After the fix, _ensure_session() runs inside _run(), so the actual
    RuntimeError surfaces through the stream's main task.
    """
    monkeypatch.setenv("LIVEKIT_API_KEY", "test-key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "test-secret")

    stt = inference.STT(model="cartesia/sonic-3")
    stream = stt.stream()

    # SpeechStream no longer eagerly grabs `_session` in __init__.
    assert not hasattr(stream, "_session")

    with pytest.raises(RuntimeError, match="http_context.open"):
        await stream._task

    await stream.aclose()


async def _record_requests() -> tuple[asyncio.Server, int, list[str]]:
    seen: list[str] = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        seen.append((await reader.readline()).decode().split()[1])
        while (await reader.readline()) not in (b"\r\n", b""):
            pass
        writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1], seen


@pytest.mark.no_concurrent  # NO_PROXY is process-wide
async def test_no_proxy_hosts_skip_the_session_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    origin, origin_port, at_origin = await _record_requests()
    proxy, proxy_port, at_proxy = await _record_requests()
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    session = http_context._create_session(
        f"http://127.0.0.1:{proxy_port}", True, aiohttp.TCPConnector()
    )
    try:
        # the proxy never dials, so the proxied host only has to be a name outside NO_PROXY
        for host in ("127.0.0.1", "localhost"):
            url = f"http://{host}:{origin_port}"
            async with session.get(url + "/get"):
                pass
            with pytest.raises(aiohttp.WSServerHandshakeError):
                await session.ws_connect(url.replace("http", "ws") + "/ws")
    finally:
        await session.close()
        for server in (origin, proxy):
            server.close()
            await server.wait_closed()

    assert at_origin == ["/get", "/ws"]
    assert [target.partition(f"//localhost:{origin_port}")[2] for target in at_proxy] == [
        "/get",
        "/ws",
    ]


@pytest.mark.no_concurrent  # NO_PROXY is process-wide
async def test_no_proxy_port_qualified_entry_matches_only_that_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    origin_a, port_a, at_origin_a = await _record_requests()
    origin_b, port_b, at_origin_b = await _record_requests()
    proxy, proxy_port, at_proxy = await _record_requests()
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", f"127.0.0.1:{port_a}")
    session = http_context._create_session(
        f"http://127.0.0.1:{proxy_port}", True, aiohttp.TCPConnector()
    )
    try:
        for port in (port_a, port_b):
            url = f"http://127.0.0.1:{port}"
            async with session.get(url + "/get"):
                pass
            with pytest.raises(aiohttp.WSServerHandshakeError):
                await session.ws_connect(url.replace("http", "ws") + "/ws")
    finally:
        await session.close()
        for server in (origin_a, origin_b, proxy):
            server.close()
            await server.wait_closed()

    assert at_origin_a == ["/get", "/ws"]
    assert at_origin_b == []
    assert [target.partition(f"//127.0.0.1:{port_b}")[2] for target in at_proxy] == [
        "/get",
        "/ws",
    ]


@pytest.mark.no_concurrent  # NO_PROXY is process-wide
@pytest.mark.parametrize(
    ("url", "no_proxy", "expected"),
    [
        ("http://127.0.0.1:7880/twirp", "127.0.0.1:7880", True),
        ("http://127.0.0.1:7880/twirp", "127.0.0.1:9000", False),
        ("http://127.0.0.1:7880/twirp", "127.0.0.1", True),
        ("https://api.internal/v1", "api.internal:443", True),
        ("https://api.internal/v1", "api.internal:8443", False),
        ("https://api.internal/v1", ".internal", True),
        ("https://api.internal:8443/v1", ".internal:8443", True),
        ("https://api.internal:443/v1", ".internal:8443", False),
        ("ws://localhost:7880/agent", "localhost:7880", True),
        ("wss://livekit.internal/agent", "livekit.internal:443", True),
        ("http://[::1]:7880/twirp", "::1", True),
        ("http://[::1]:7880/twirp", "[::1]", True),
        ("http://[::1]:7880/twirp", "[::1]:7880", True),
        ("http://[::1]:7880/twirp", "[::1]:9000", False),
        ("http://[::1]/twirp", "[::1]:80", True),
        ("http://[0:0:0:0:0:0:0:1]:7880/twirp", "[0:0:0:0:0:0:0:1]:7880", True),
        ("http://[0:0:0:0:0:0:0:1]:7880/twirp", "[0:0:0:0:0:0:0:1]:9000", False),
        ("http://[::1]:7880/twirp", "[0:0:0:0:0:0:0:1]:7880", True),
        ("http://[0:0:0:0:0:0:0:1]:7880/twirp", "0:0:0:0:0:0:0:1", True),
        ("http://[fd00::1]:7880/twirp", "fd00:0:0:0:0:0:0:1", True),
        ("http://[fd00::1:2]:7880/twirp", "fd00:0:0:0:0:0:0:1", False),
        ("http://[fd00::1:2]:7880/twirp", "fd00::1", False),
        ("https://[2001:db8::1]:8443/v1", "[2001:0DB8:0000:0000:0000:0000:0000:0001]:8443", True),
        ("https://[2001:db8::1]:443/v1", "[2001:0DB8:0000:0000:0000:0000:0000:0001]:8443", False),
        ("https://xn--bcher-kva.internal:8443/v1", "xn--bcher-kva.internal:8443", True),
        ("https://xn--bcher-kva.internal:9443/v1", "xn--bcher-kva.internal:8443", False),
        ("https://xn--bcher-kva.internal:8443/v1", "bücher.internal:8443", True),
        ("https://xn--bcher-kva.internal:8443/v1", "xn--bcher-kva.internal", True),
        ("http://example.com/", "*", True),
        ("http://example.com/", None, False),
    ],
)
def test_should_bypass_proxy_matches_ports_and_ipv6(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    no_proxy: str | None,
    expected: bool,
) -> None:
    monkeypatch.delenv("no_proxy", raising=False)
    if no_proxy is None:
        monkeypatch.delenv("NO_PROXY", raising=False)
    else:
        monkeypatch.setenv("NO_PROXY", no_proxy)
    assert http_context._should_bypass_proxy(URL(url)) is expected


@pytest.mark.no_concurrent  # NO_PROXY is process-wide
async def test_no_proxy_leaves_an_explicit_session_proxy_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    origin, origin_port, at_origin = await _record_requests()
    proxy, proxy_port, at_proxy = await _record_requests()
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    session = http_context._create_session(
        f"http://127.0.0.1:{proxy_port}", False, aiohttp.TCPConnector()
    )
    try:
        async with session.get(f"http://127.0.0.1:{origin_port}/get"):
            pass
    finally:
        await session.close()
        for server in (origin, proxy):
            server.close()
            await server.wait_closed()

    assert at_origin == []
    assert [target.partition(f"//127.0.0.1:{origin_port}")[2] for target in at_proxy] == ["/get"]


def _no_initialize(proc: JobProcess) -> None:
    pass


async def _request_three_routes(ctx: JobContext) -> None:
    origin_port, proxy = ctx.proc.user_arguments
    session = http_context.http_session()
    # the proxy never dials, so the proxied host only has to be a name outside NO_PROXY
    async with session.get(f"http://localhost:{origin_port}/env"):
        pass
    origin = f"http://127.0.0.1:{origin_port}"
    async with session.get(f"{origin}/default"):
        pass
    async with session.get(f"{origin}/explicit", proxy=proxy):
        pass
    ctx.shutdown("requests sent")


@pytest.mark.no_concurrent  # NO_PROXY is process-wide
@pytest.mark.parametrize("executor_type", [JobExecutorType.PROCESS, JobExecutorType.THREAD])
async def test_job_session_applies_no_proxy_only_to_the_env_proxy(
    monkeypatch: pytest.MonkeyPatch, executor_type: JobExecutorType
) -> None:
    origin, origin_port, at_origin = await _record_requests()
    proxy, proxy_port, at_proxy = await _record_requests()
    proxy_url = f"http://127.0.0.1:{proxy_port}"
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    pool = ipc.proc_pool.ProcPool(
        initialize_process_fnc=_no_initialize,
        job_entrypoint_fnc=_request_three_routes,
        session_end_fnc=None,
        simulation_end_fnc=None,
        num_idle_processes=1,
        job_executor_type=executor_type,
        initialize_timeout=20.0,
        close_timeout=20.0,
        session_end_timeout=300.0,
        inference_executor=None,
        memory_warn_mb=0,
        memory_limit_mb=0,
        http_proxy=proxy_url,
        http_proxy_from_env=True,
        mp_ctx=mp.get_context("spawn"),
        loop=asyncio.get_running_loop(),
    )

    @pool.on("process_created")
    def _on_created(proc: ipc.job_executor.JobExecutor) -> None:
        proc.user_arguments = (origin_port, proxy_url)

    info = job.RunningJobInfo(
        job=agent.Job(id=f"fake_job_{uuid.uuid4().hex}", type=agent.JobType.JT_ROOM),
        url="fake_url",
        token="fake_token",
        accept_arguments=job.JobAcceptArguments(name="", identity="", metadata=""),
        worker_id="fake_id",
        fake_job=True,
    )
    try:
        await pool.start()
        await pool.launch_job(info).wait_for_launch()
        deadline = time.monotonic() + 20
        while (len(at_origin), len(at_proxy)) != (1, 2) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
    finally:
        await pool.aclose()
        for server in (origin, proxy):
            server.close()
            await server.wait_closed()

    # the env proxy reaches the job and is skipped for a NO_PROXY host; a request's own proxy is kept
    assert at_origin == ["/default"]
    assert [target.split(f":{origin_port}")[1] for target in at_proxy] == ["/env", "/explicit"]
