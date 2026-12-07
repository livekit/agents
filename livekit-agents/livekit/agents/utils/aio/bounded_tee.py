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
        self._pull: asyncio.Task[None] | None = None
        self._done = False
        self._error: Exception | None = None
        self._children = tuple(_Peer(self, i) for i in range(n))

    def __getitem__(self, index: int) -> _Peer[T]:
        return self._children[index]

    async def __aenter__(self) -> BoundedTee[T]:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def _produce_one(self) -> None:
        try:
            value = await anext(self._source)
        except StopAsyncIteration:
            async with self._condition:
                self._done = True
                self._condition.notify_all()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            async with self._condition:
                self._error = exc
                self._done = True
                self._condition.notify_all()
        else:
            async with self._condition:
                for buffer in self._buffers.values():
                    buffer.append(value)
                self._condition.notify_all()
        finally:
            async with self._condition:
                self._pull = None
                self._condition.notify_all()

    async def _next(self, index: int) -> T:
        async with self._condition:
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
                if self._pull is None and all(
                    len(b) < self._limit for b in self._buffers.values()
                ):
                    self._pull = asyncio.create_task(self._produce_one())
                await self._condition.wait()
        raise StopAsyncIteration

    async def _close_peer(self, index: int) -> None:
        async with self._condition:
            self._buffers.pop(index, None)
            self._condition.notify_all()
            last = not self._buffers
        if last:
            await self.aclose()

    async def aclose(self) -> None:
        """Close all peers and wait for the in-flight upstream read to stop."""
        async with self._condition:
            self._buffers.clear()
            self._done = True
            task = self._pull
            self._condition.notify_all()
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        close = getattr(self._source, "aclose", None)
        if close is not None:
            await close()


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
