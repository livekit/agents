"""A front desk delegating to its backend through the configured project (`LIVEKIT_URL`, key and
secret): the call's room, the project's endpoint routing and AgentDB. Without the project the
test fails, as the other project journeys do."""

import asyncio
import contextlib

from livekit.agents.storage import AgentDBStorage, Thread

from .framework.app import E2E

# the app's words; importing it would open AgentDB in the test process
REQUEST = "look up the audit"
ACKNOWLEDGEMENT = "One moment."
RESULT = "Three documents mention the audit."
PHRASES = {500: REQUEST}
PARTITION = "backend"
# how long the call stays quiet after the result, in which a second copy would be heard
QUIET_SECONDS = 5.0


async def test_a_call_hears_once_the_result_its_backend_returned_through_the_project(
    e2e: E2E, thread: str
) -> None:
    app = await e2e.start_app("tests.e2e.apps.delegation_cloud", voice=True, project=True)
    async with e2e.voice_client(app, phrases=PHRASES, thread_id=thread) as caller:
        await caller.say(REQUEST)
        heard = [await caller.hear()]
        while heard[-1].text != RESULT:
            heard.append(await caller.hear())
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(QUIET_SECONDS):
                while True:
                    heard.append(await caller.hear())

    assert [speech.text for speech in heard if speech.text != ACKNOWLEDGEMENT] == [RESULT]
    assert all(speech.audio_seconds > 0 for speech in heard)
    storage = AgentDBStorage()
    try:
        [task] = await Thread(storage, thread).partition(PARTITION).tasks()
    finally:
        await storage.aclose()
    assert task.status == "completed"
