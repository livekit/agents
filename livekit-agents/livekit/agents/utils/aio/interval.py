from __future__ import annotations

import asyncio
from typing import Any


def _finish_fut(fut: asyncio.Future[Any]) -> None:
    if fut.cancelled():
        return
    fut.set_result(None)


# MissedBehaviour is "Delay"
class Interval:
    def __init__(self, interval: float) -> None:
        self._interval = interval
        # None means "never ticked" — a clock reading of 0.0 is a valid time and
        # must not be mistaken for the unset sentinel (virtual clocks start at 0).
        self._last_sleep: float | None = None
        self._i = 0
        self._handler: asyncio.TimerHandle | None = None
        self._fut: asyncio.Future[Any] | None = None
        self._ticking = False

    def reset(self) -> None:
        fut, handler = self._fut, self._handler
        if fut is not None and not fut.done() and handler is not None and not handler.cancelled():
            handler.cancel()
            loop = asyncio.get_event_loop()
            self._handler = loop.call_later(self._interval, _finish_fut, fut)
            return
        self._last_sleep = None

    async def tick(self) -> int:
        if self._ticking:
            raise RuntimeError("concurrent tick() calls are not supported")
        self._ticking = True
        try:
            loop = asyncio.get_event_loop()

            if self._last_sleep is not None:
                self._fut = fut = loop.create_future()
                delay = self._last_sleep - loop.time() + self._interval
                self._handler = handler = loop.call_later(delay, _finish_fut, fut)
                try:
                    await fut
                finally:
                    handler.cancel()
                    self._fut = None
                    self._handler = None
                self._i += 1

            self._last_sleep = loop.time()
            return self._i
        finally:
            self._ticking = False

    def __aiter__(self) -> Interval:
        return self

    async def __anext__(self) -> int:
        return await self.tick()


def interval(interval: float) -> Interval:
    return Interval(interval)
