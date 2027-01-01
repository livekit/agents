"""Opt-in lossless fan-out with bounded per-peer buffers."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator
from typing import Generic, TypeVar

T = TypeVar("T")


class BoundedTee(Generic[T]):
    """Single-loop fan-out; the slowest live peer backpressures upstream.

    Consume peers concurrently, and explicitly close any abandoned peer.
    One pending read per peer is supported. Use as an async context manager.
    """

    def __init__(self, source: AsyncIterable[T], n: int = 2, *, max_buffered_items: int):
        if n < 1 or max_buffered_items < 1:
            raise ValueError("positive peer count and buffer limit required")
        self._source = aiter(source)
        self._limit = max_buffered_items
        self._buffers = {i: deque[T]() for i in range(n)}
        self._condition = asyncio.Condition()
        self._waiting: set[int] = set()
        self._producer: asyncio.Task[None] | None = None
        self._reading_source = False
        self._closed = False
        self._done = False
        self._error: BaseException | None = None
        self._close_error: BaseException | None = None
        self._children = tuple(_Peer(self, i) for i in range(n))

    def __getitem__(self, index: int) -> _Peer[T]:
        return self._children[index]

    async def __aenter__(self) -> BoundedTee[T]:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    def _can_produce(self) -> bool:
        return (
            bool(self._buffers)
            and all(len(buffer) < self._limit for buffer in self._buffers.values())
            and any(i in self._buffers and not self._buffers[i] for i in self._waiting)
        )

    async def _produce(self) -> None:
        # One task owns all reads and source finalization, preserving ContextVars.
        try:
            while True:
                async with self._condition:
                    await self._condition.wait_for(lambda: self._closed or self._can_produce())
                    if self._closed:
                        break
                    self._reading_source = True
                try:
                    value = await anext(self._source)
                finally:
                    self._reading_source = False
                async with self._condition:
                    if not self._closed:
                        for buffer in self._buffers.values():
                            buffer.append(value)
                        self._condition.notify_all()
        except StopAsyncIteration:
            pass
        except asyncio.CancelledError as exc:
            if not self._closed:
                self._error = exc
        except Exception as exc:
            self._error = exc
        finally:
            try:
                close = getattr(self._source, "aclose", None)
                if close is not None:
                    await close()
            except (asyncio.CancelledError, Exception) as exc:
                # Cleanup cancellation is not the one used to interrupt anext().
                # An upstream read failure takes precedence over a cleanup failure.
                if self._error is None:
                    self._error = exc
                    self._close_error = exc
            finally:
                async with self._condition:
                    self._done = True
                    self._condition.notify_all()

    async def _next(self, index: int) -> T:
        async with self._condition:
            try:
                while index in self._buffers:
                    buffer = self._buffers[index]
                    if buffer:
                        value = buffer.popleft()
                        self._condition.notify_all()
                        return value
                    if self._done:
                        if self._error is not None:
                            raise self._error
                        raise StopAsyncIteration
                    self._waiting.add(index)
                    if self._producer is None:
                        self._producer = asyncio.create_task(self._produce())
                    self._condition.notify_all()
                    await self._condition.wait()
            finally:
                self._waiting.discard(index)
                self._condition.notify_all()
        raise StopAsyncIteration

    async def _close_peer(self, index: int) -> None:
        async with self._condition:
            removed = self._buffers.pop(index, None)
            self._waiting.discard(index)
            last = removed is not None and not self._buffers
            self._condition.notify_all()
        if last:
            await self.aclose()

    async def aclose(self) -> None:
        """Close all peers and await the single upstream cleanup task."""
        async with self._condition:
            if not self._closed:
                self._closed = True
                self._buffers.clear()
                self._waiting.clear()
                if self._producer is None:
                    self._producer = asyncio.create_task(self._produce())
                elif self._reading_source:
                    self._producer.cancel()
                self._condition.notify_all()
            task = self._producer
        if task is not None:
            await asyncio.shield(task)
        if self._close_error is not None:
            raise self._close_error


class _Peer(AsyncIterator[T]):
    def __init__(self, owner: BoundedTee[T], index: int):
        self._owner = owner
        self._index = index
        self._reading = False

    async def __anext__(self) -> T:
        if self._reading:
            raise RuntimeError("concurrent reads on one tee peer are unsupported")
        self._reading = True
        try:
            return await self._owner._next(self._index)
        except asyncio.CancelledError:
            await self.aclose()
            raise
        except (StopAsyncIteration, Exception):
            await self.aclose()
            raise
        finally:
            self._reading = False

    async def aclose(self) -> None:
        await self._owner._close_peer(self._index)
