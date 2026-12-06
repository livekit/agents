from __future__ import annotations

import contextlib
import contextvars
import functools
import os
import ssl
import urllib.request
from collections.abc import AsyncIterator, Callable
from typing import Any

import aiohttp
import certifi
from yarl import URL

from ..log import logger

_ClientFactory = Callable[[], aiohttp.ClientSession]
_ContextVar = contextvars.ContextVar[_ClientFactory | None]("agent_http_session")


def _has_system_trust_store() -> bool:
    """Whether OpenSSL's default verify paths resolve to something on disk.

    cert_store_stats() can't tell us this: a hashed capath dir loads lazily and
    reports 0 even when present.
    """
    paths = ssl.get_default_verify_paths()
    return bool(
        (paths.cafile and os.path.exists(paths.cafile))
        or (paths.capath and os.path.isdir(paths.capath))
    )


def _set_default_cert_env() -> None:
    """Point ``SSL_CERT_FILE`` at certifi when there's no system trust store.

    Unlike building an ``SSLContext``, the env var also reaches job subprocesses
    (which inherit it) and the Rust livekit-rtc SDK, since both OpenSSL and
    rustls-native-certs honor it. Otherwise room connections in minimal
    containers fail with "no native root CA certificates found".
    """
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return
    if _has_system_trust_store():
        return
    os.environ["SSL_CERT_FILE"] = certifi.where()
    logger.debug("no system trust store found, setting SSL_CERT_FILE to the certifi bundle")


def _create_ssl_context() -> ssl.SSLContext:
    """TLS context for the shared http session.

    Falls back to certifi when no system trust store is resolvable (e.g. minimal
    containers without ca-certificates); ``SSL_CERT_FILE`` / ``SSL_CERT_DIR``
    take precedence.

    Building a context parses the whole CA bundle, so the process builds one per
    trust configuration and every job's session shares it. An ``SSLContext`` is
    safe to share across threads and event loops. Like aiohttp's own default
    context, it is not reloaded: a CA bundle replaced at the same path takes
    effect when the process restarts.
    """
    return _ssl_context_for(os.environ.get("SSL_CERT_FILE"), os.environ.get("SSL_CERT_DIR"))


@functools.cache
def _ssl_context_for(cafile: str | None, capath: str | None) -> ssl.SSLContext:
    if cafile or capath:
        return ssl.create_default_context(cafile=cafile, capath=capath)

    ctx = ssl.create_default_context()
    if not _has_system_trust_store():
        ctx.load_verify_locations(cafile=certifi.where())
    return ctx


def _bypasses_proxy(url: URL) -> bool:
    # with NO_PROXY set, proxy_bypass reads only the environment, never the OS proxy settings
    no_proxy = os.environ.get("no_proxy") or os.environ.get("NO_PROXY")
    host = url.host
    if not (no_proxy and host):
        return False
    if urllib.request.proxy_bypass(host):
        return True
    # rules with a port, and bracketed IPv6 rules, only match a host:port candidate
    bracketed = f"[{host}]" if ":" in host else host
    return url.port is not None and bool(urllib.request.proxy_bypass(f"{bracketed}:{url.port}"))


class _NoProxyClientRequest(aiohttp.ClientRequest):
    """Sends hosts listed in NO_PROXY direct, also when the session was given a proxy.

    aiohttp applies NO_PROXY only to a proxy it reads from the environment itself, while the
    worker resolves HTTPS_PROXY / HTTP_PROXY once and hands the result to its sessions.
    """

    # the rest is passed through as given, so a change to aiohttp's other parameters can't
    # break requests
    def update_proxy(self, proxy: URL | None, *args: Any, **kwargs: Any) -> None:
        if proxy is not None and _bypasses_proxy(self.url):
            proxy = None
        super().update_proxy(proxy, *args, **kwargs)


def _new_session_ctx() -> _ClientFactory:
    g_session: aiohttp.ClientSession | None = None

    def _new_session() -> aiohttp.ClientSession:
        nonlocal g_session
        if g_session is None or g_session.closed:
            logger.debug("http_session(): creating a new httpclient ctx")

            from ..job import get_job_context

            try:
                http_proxy = get_job_context().proc.http_proxy
            except RuntimeError:
                http_proxy = None

            connector = aiohttp.TCPConnector(
                limit_per_host=50,
                keepalive_timeout=120,  # the default is only 15s
                ssl=_create_ssl_context(),
            )
            g_session = aiohttp.ClientSession(
                proxy=http_proxy, connector=connector, request_class=_NoProxyClientRequest
            )
        return g_session

    _ContextVar.set(_new_session)
    return _new_session


def http_session() -> aiohttp.ClientSession:
    """Optional utility function to avoid having to manually manage an aiohttp.ClientSession lifetime.
    On job processes, this http session will be bound to the main event loop.
    """  # noqa: E501

    val = _ContextVar.get(None)
    if val is None:
        raise RuntimeError(
            "Attempted to use an http session outside of a job context. This is probably because you are trying to use a plugin without using the agent worker api. "  # noqa: E501
            "If you're running plugins outside the agent worker (e.g. tests or scripts), wrap your code with `async with livekit.agents.utils.http_context.open(): ...`. "  # noqa: E501
            "Alternatively, create your own aiohttp.ClientSession, pass it into the plugin constructor as a kwarg, and manage its lifecycle."  # noqa: E501
        )

    return val()


async def _close_http_ctx() -> None:
    val = _ContextVar.get(None)
    if val is not None:
        logger.debug("http_session(): closing the httpclient ctx")
        await val().close()
        _ContextVar.set(None)


@contextlib.asynccontextmanager
async def open() -> AsyncIterator[aiohttp.ClientSession]:  # noqa: A001
    """Bind a process-local aiohttp.ClientSession to the current asyncio context.

    Use this when running plugins outside a job worker (e.g. tests, scripts,
    notebooks) so that ``http_session()`` returns a usable session inside the
    ``async with`` block. The session is closed and the context is reset on exit.

    If an http session context is already bound (nested call, or already set up
    by the worker), this is a no-op pass-through — the existing session is
    yielded and left untouched on exit.

    Example::

        async with utils.http_context.open():
            async with AgentSession() as session:
                await session.start(MyAgent())
    """
    if _ContextVar.get(None) is not None:
        yield _ContextVar.get()()  # type: ignore[misc]
        return

    factory = _new_session_ctx()
    try:
        yield factory()
    finally:
        await _close_http_ctx()
