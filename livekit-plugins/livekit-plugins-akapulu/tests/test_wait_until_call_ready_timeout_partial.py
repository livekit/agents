"""Timeout must not succeed when only _ready_emitted is set."""

from __future__ import annotations

import asyncio
import uuid

from livekit.plugins.akapulu.avatar import AvatarSession


async def test_wait_until_call_ready_times_out_if_only_ready_emitted() -> None:
    avatar = AvatarSession(
        avatar_id=str(uuid.uuid4()),
        session_id=str(uuid.uuid4()),
    )
    avatar._ready_emitted = True
    if avatar._call_ready.is_set():
        raise RuntimeError("test setup requires _call_ready unset")

    try:
        await avatar.wait_until_call_ready(timeout=0.05)
    except TimeoutError as exc:
        if "call_is_ready was not set" not in str(exc):
            raise RuntimeError(f"unexpected TimeoutError text: {exc!r}") from exc
        return
    except BaseException as exc:
        raise RuntimeError(f"expected TimeoutError for partial ready; got {exc!r}") from exc
    raise RuntimeError(
        "wait_until_call_ready returned success with _ready_emitted but no _call_ready"
    )


def test_wait_until_call_ready_times_out_if_only_ready_emitted_sync() -> None:
    asyncio.run(test_wait_until_call_ready_times_out_if_only_ready_emitted())


if __name__ == "__main__":
    test_wait_until_call_ready_times_out_if_only_ready_emitted_sync()
    print("ok")
