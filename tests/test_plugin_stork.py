from __future__ import annotations

import asyncio

import pytest

from livekit import rtc
from livekit.plugins import stork

pytestmark = pytest.mark.unit


class FakeParticipant:
    identity = "agent-1"

    def __init__(self):
        self.attributes = {}

    async def set_attributes(self, attrs):
        self.attributes.update(attrs)


class FakeRoom:
    name = "room"

    def __init__(self, connected=True):
        self.local_participant = FakeParticipant()
        self._connected = connected
        self.handlers = {}

    def isconnected(self):
        return self._connected

    def on(self, event, fn):
        self.handlers[event] = fn

    def off(self, event, fn):
        self.handlers.pop(event, None)


def test_avatar_values(monkeypatch):
    monkeypatch.delenv("STORK_AVATAR", raising=False)
    assert stork.AvatarSession().avatar == "a"
    assert stork.AvatarSession(avatar="c").avatar == "c"
    assert stork.AvatarSession(avatar="https://x.example/me.json").avatar == "https://x.example/me"
    monkeypatch.setenv("STORK_AVATAR", "d")
    assert stork.AvatarSession().avatar == "d"
    for bad in [
        "",
        "http://x.example/me",
        "A B",
        "javascript:alert(1)",
        "https://x.example/a b",
        "https://x.example/me.json?v=2",
        "https://x.example/me#top",
        "https://[x.example/me",
        "https://x.example",
        "https://x.example/",
        "https://x.example/dir/",
        "https://x.example/dir/.json",
        "https://x.json",
        "https://x.example/me?",
        "https://x.example/me#",
    ]:
        with pytest.raises(stork.StorkException):
            stork.AvatarSession(avatar=bad)


def test_start_announces_and_close_clears():
    async def run():
        room = FakeRoom()
        avatar = stork.AvatarSession(avatar="b")
        await avatar.start(object(), room)
        assert room.local_participant.attributes == {stork.ATTRIBUTE_AVATAR: "b"}
        assert avatar.avatar_identity == "agent-1" and avatar.provider == "stork"
        await avatar.wait_for_join(timeout=0.01)  # nothing joins, so it must not wait
        await avatar.set_avatar("c")
        assert room.local_participant.attributes[stork.ATTRIBUTE_AVATAR] == "c"
        await avatar.aclose()
        assert room.local_participant.attributes[stork.ATTRIBUTE_AVATAR] == ""
        await avatar.aclose()  # a second close is harmless

    asyncio.run(run())


def test_start_before_the_room_is_connected():
    async def run():
        room = FakeRoom(connected=False)
        avatar = stork.AvatarSession(avatar="a")
        await avatar.start(object(), room)
        assert room.local_participant.attributes == {}
        room._connected = True
        room.handlers["connection_state_changed"](rtc.ConnectionState.CONN_CONNECTED)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert room.local_participant.attributes == {stork.ATTRIBUTE_AVATAR: "a"}
        assert "connection_state_changed" not in room.handlers

    asyncio.run(run())


def test_close_cancels_a_pending_publish():
    async def run(started: bool):
        room = FakeRoom(connected=False)
        sent = []
        release = asyncio.Event()

        async def set_attributes(attrs):
            if attrs[stork.ATTRIBUTE_AVATAR]:
                await release.wait()
            sent.append(attrs[stork.ATTRIBUTE_AVATAR])

        room.local_participant.set_attributes = set_attributes
        avatar = stork.AvatarSession(avatar="a")
        await avatar.start(object(), room)
        room._connected = True
        room.handlers["connection_state_changed"](rtc.ConnectionState.CONN_CONNECTED)
        task = avatar._publish_task
        assert task is not None
        if started:
            await asyncio.sleep(0)  # the publish is now waiting on the room
        await avatar.aclose()
        release.set()
        await asyncio.sleep(0)
        assert task.cancelled()
        assert sent == [""]  # cleared, and not announced again afterwards

    asyncio.run(run(started=False))
    asyncio.run(run(started=True))
