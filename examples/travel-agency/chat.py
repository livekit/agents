"""A terminal chat with the front desk's text door, printing every frame of every task as it comes.

    uv run python chat.py            # a new thread
    uv run python chat.py AT_...     # continue a thread

Each message is its own task, watched in the background: under the live inbox the next message
goes while earlier tasks still stream. `/cancel <task id>` cancels a task, `/quit` leaves.
"""

import asyncio
import os
import sys
import uuid

from a2a.types.a2a_pb2 import TaskState
from dotenv import load_dotenv

# public through `__all__ +=`, which mypy does not follow
from livekit.agents.a2a import (  # type: ignore[attr-defined]
    AgentClient,
    AgentThreadGrant,
    Credentials,
    TextPart,
)

load_dotenv()

DEPLOYMENT = os.environ.get("LIVEKIT_AGENT_DEPLOYMENT", "_")
BASE = os.environ["LIVEKIT_URL"].replace("ws", "http", 1)
FRONTEND = f"{BASE}/agents/{os.environ.get('CHAT_AGENT', 'getaway')}/{DEPLOYMENT}/{os.environ.get('CHAT_ENDPOINT', 'frontend')}"


async def main() -> None:
    credentials = Credentials(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
    thread_id = sys.argv[1] if len(sys.argv) > 1 else None
    if thread_id:
        grant = AgentThreadGrant(thread_ids=[thread_id], read=True, write=True)
    else:
        grant = AgentThreadGrant(scope=f"chat:{uuid.uuid4()}", create=True, read=True, write=True)
    client = AgentClient(FRONTEND, token=credentials.thread_grant_token(grant))
    watching: set[asyncio.Task[None]] = set()
    started = asyncio.Event()

    async def watch(text: str) -> None:
        nonlocal thread_id
        try:
            reply = await client.send(text, thread_id=thread_id)
        finally:
            started.set()
        thread_id = thread_id or reply.thread_id
        async for update in reply:
            state = TaskState.Name(update.state).removeprefix("TASK_STATE_").lower()
            flags = sorted({key.rsplit("/", 1)[-1] for key in update.metadata})
            line = update.text or "".join(
                p.text for a in update.artifacts for p in a.parts if isinstance(p, TextPart)
            )
            print(f"\n  [{update.task_id} {state}{' ' + ','.join(flags) if flags else ''}] {line}")

    loop = asyncio.get_running_loop()
    try:
        while True:
            text = (await loop.run_in_executor(None, input, "> ")).strip()
            if text == "/quit":
                break
            if text.startswith("/cancel "):
                try:
                    update = await client.cancel(text.split()[1], thread_id=thread_id)
                    print(f"  {TaskState.Name(update.state)}")
                except (RuntimeError, ValueError) as e:
                    # a task that already ended, or an id the thread does not have
                    print(f"  not canceled: {e}")
                continue
            if not text:
                continue
            started.clear()
            task = asyncio.create_task(watch(text))
            watching.add(task)
            task.add_done_callback(watching.discard)
            # the first message names the thread the next ones continue
            await started.wait()
            print(f"  (thread {thread_id})")
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        for task in watching:
            task.cancel()
        await client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
