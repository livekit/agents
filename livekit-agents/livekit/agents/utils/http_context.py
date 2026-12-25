from __future__ import annotations

import contextlib
import contextvars
import functools
import ipaddress
import os
import ssl
from collections.abc import AsyncIterator, Callable
from typing import Any
from urllib.request import (  # type: ignore[attr-defined]
    getproxies_environment,
    proxy_bypass_environment,
)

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
        ctx = ssl.create_default_context(cafile=cafile, capath=capath)
    else:
        ctx = ssl.create_default_context()
        if not _has_system_trust_store():
            ctx.load_verify_locations(cafile=certifi.where())
    ctx.set_alpn_protocols(["http/1.1"])
    return ctx


def _normalize_ipv6_no_proxy(no_proxy: str) -> str:
    """Canonicalize IPv6 literals inside a ``NO_PROXY`` list to bracketed form.

    Wrapping bare IPv6 entries in ``[...]`` lets ``proxy_bypass_environment`` match
    them against bracketed ``[addr]:port`` targets without ``_splitport`` mistaking a
    trailing numeric IPv6 group (e.g. ``:2`` in ``fd00::1:2``) for a port.
    """
    entries: list[str] = []
    for raw in no_proxy.split(","):
        entry = raw.strip()
        if not entry or ":" not in entry:
            entries.append(entry)
            continue
        if entry.startswith("["):
            addr, sep, rest = entry[1:].partition("]")
            if sep and (not rest or rest.startswith(":")):
                try:
                    entries.append(f"[{ipaddress.IPv6Address(addr)}]{rest}")
                    continue
                except ValueError:
                    pass
        else:
            try:
                entries.append(f"[{ipaddress.IPv6Address(entry)}]")
                continue
            except ValueError:
                pass
        entries.append(entry)
    return ",".join(entries)


def _should_bypass_proxy(url: URL) -> bool:
    """Whether ``url`` matches a ``NO_PROXY`` / ``no_proxy`` environment entry.

    Includes the port so port-qualified entries (e.g. ``127.0.0.1:7880`` or
    ``.internal:8443``) match alongside host-only entries, checks both decoded
    and ASCII Punycode host spellings when they differ, and normalizes IPv6
    literals across bare and RFC 3986 bracketed forms (``::1``, ``[::1]``,
    ``[::1]:7880``).
    """
    host = url.host
    if not host:
        return False

    port = url.port
    if ":" in host:
        proxies: dict[str, str] = getproxies_environment()
        no_proxy = proxies.get("no")
        if not no_proxy:
            return False
        try:
            host = str(ipaddress.IPv6Address(host))
        except ValueError:
            pass
        normalized = {"no": _normalize_ipv6_no_proxy(no_proxy)}
        bracketed = f"[{host}]:{port}" if port is not None else f"[{host}]"
        return bool(proxy_bypass_environment(bracketed, proxies=normalized))

    candidates = [host]
    if url.raw_host and url.raw_host != host:
        candidates.append(url.raw_host)
    for candidate in candidates:
        target = f"{candidate}:{port}" if port is not None else candidate
        if proxy_bypass_environment(target):
            return True
    return False


def _env_proxy_request_class(proxy: str) -> type[aiohttp.ClientRequest]:
    env_proxy = URL(proxy)

    class _EnvProxyClientRequest(aiohttp.ClientRequest):
        """Uses the env proxy for a request with no proxy of its own, unless NO_PROXY lists the host."""

        def update_proxy(self, proxy: URL | None, *args: Any, **kwargs: Any) -> None:
            if proxy is None and not _should_bypass_proxy(self.url):
                proxy = env_proxy
            super().update_proxy(proxy, *args, **kwargs)

    return _EnvProxyClientRequest


def _create_session(
    http_proxy: str | None, from_env: bool, connector: aiohttp.BaseConnector
) -> aiohttp.ClientSession:
    # NO_PROXY covers only the env proxy; an explicit one, session or request, is always used
    if http_proxy and from_env:
        return aiohttp.ClientSession(
            connector=connector, request_class=_env_proxy_request_class(http_proxy)
        )
    return aiohttp.ClientSession(proxy=http_proxy or None, connector=connector)


def _new_session_ctx() -> _ClientFactory:
    g_session: aiohttp.ClientSession | None = None

    def _new_session() -> aiohttp.ClientSession:
        nonlocal g_session
        if g_session is None or g_session.closed:
            logger.debug("http_session(): creating a new httpclient ctx")

            from ..job import get_job_context

            try:
                proc = get_job_context().proc
                http_proxy, from_env = proc.http_proxy, proc.http_proxy_from_env
            except RuntimeError:
                http_proxy, from_env = None, False

            connector = aiohttp.TCPConnector(
                limit_per_host=50,
                keepalive_timeout=120,  # the default is only 15s
                ssl=_create_ssl_context(),
            )
            g_session = _create_session(http_proxy, from_env, connector)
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
