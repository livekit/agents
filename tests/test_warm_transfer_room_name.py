import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import jwt
import pytest

from livekit import rtc
from livekit.agents import JobContext, job, utils
from livekit.agents.beta.workflows import (
    TwilioConnectorWarmTransferTask,
    WarmTransferTask,
    warm_transfer,
)
from livekit.agents.llm import ToolError
from livekit.protocol import agent, models

pytestmark = [pytest.mark.unit, pytest.mark.no_concurrent]

_KEY_MODE_ENV = {
    "LIVEKIT_API_KEY": "devkey",
    "LIVEKIT_API_SECRET": "secret" * 6,
    "LIVEKIT_TOKEN": "",
}


@pytest.fixture(autouse=True)
def mock_background_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        warm_transfer,
        "BackgroundAudioPlayer",
        lambda *a, **k: Mock(start=AsyncMock(), play=Mock()),
    )


def create_task(kind: str, **options: Any) -> WarmTransferTask:
    if kind == "sip":
        return WarmTransferTask("+15555550123", sip_trunk_id="test-trunk", **options)
    return TwilioConnectorWarmTransferTask(
        "+15555550123",
        twilio_from_number="+15555550124",
        twilio_account_sid="AC_test_account",
        twilio_auth_token="test-token",
        **options,
    )


def _setup_dial_mocks(
    monkeypatch: pytest.MonkeyPatch,
    task: WarmTransferTask,
    *,
    caller_room_name: str = "caller-123",
) -> SimpleNamespace:
    caller_room = Mock(name="caller-room")
    caller_room.name = caller_room_name
    caller_room.local_participant.identity = "caller-agent"
    task._caller_room = caller_room

    bg_audio = task._background_audio

    monkeypatch.setattr(
        task,
        "_get_activity_or_raise",
        lambda: SimpleNamespace(
            session=SimpleNamespace(vad=None, llm=None, stt=None, tts=None, turn_detection=None)
        ),
    )

    info = job.RunningJobInfo(
        job=agent.Job(id="AJ_transfer", room=models.Room(name=caller_room_name)),
        url="wss://example.test",
        token="",
        accept_arguments=job.JobAcceptArguments(name="", identity="caller-agent", metadata=""),
        worker_id="AW_test",
        fake_job=True,
    )
    ctx = JobContext(
        proc=MagicMock(),
        info=info,
        room=caller_room,
        on_connect=lambda: None,
        on_shutdown=lambda _: None,
        inference_executor=MagicMock(),
    )
    create_sip_participant = AsyncMock()
    connect_twilio_call = AsyncMock(
        return_value=SimpleNamespace(connect_url="wss://connector.example.test/stream")
    )
    move_participant = AsyncMock()
    ctx.__dict__["api"] = SimpleNamespace(
        sip=SimpleNamespace(create_sip_participant=create_sip_participant),
        connector=SimpleNamespace(connect_twilio_call=connect_twilio_call),
        room=SimpleNamespace(move_participant=move_participant),
    )
    create_token_spy = AsyncMock(wraps=ctx.create_participant_token)
    monkeypatch.setattr(ctx, "create_participant_token", create_token_spy)
    monkeypatch.setattr(warm_transfer, "get_job_context", lambda: ctx)

    room = Mock(spec=rtc.Room)
    room.name = ""

    async def fake_connect(ws_url: str, token: str) -> None:
        payload = jwt.decode(token, _KEY_MODE_ENV["LIVEKIT_API_SECRET"], algorithms=["HS256"])
        room.name = payload["video"]["room"]

    room.connect = AsyncMock(side_effect=fake_connect)
    room.disconnect = AsyncMock()
    room.on = Mock()
    room.off = Mock()
    monkeypatch.setattr(rtc, "Room", lambda: room)

    human_sess = Mock()
    human_sess.start = AsyncMock()
    human_sess.shutdown = Mock()
    human_sess.room_io = SimpleNamespace(room=room)
    monkeypatch.setattr(warm_transfer, "AgentSession", Mock(return_value=human_sess))
    monkeypatch.setattr(warm_transfer, "Agent", Mock())

    if isinstance(task, TwilioConnectorWarmTransferTask):
        monkeypatch.setattr(
            task,
            "_twilio_request",
            AsyncMock(return_value={"sid": "CA_test_transfer"}),
        )
        monkeypatch.setattr(task, "_wait_for_human_agent", AsyncMock())
        monkeypatch.setattr(utils.http_context, "http_session", Mock())

    return SimpleNamespace(
        bg_audio=bg_audio,
        create_token=create_token_spy,
        create_sip_participant=create_sip_participant,
        connect_twilio_call=connect_twilio_call,
        move_participant=move_participant,
        room=room,
        human_sess=human_sess,
    )


@pytest.mark.parametrize("kind", ["sip", "twilio"])
def test_empty_room_name_is_rejected(kind: str) -> None:
    with pytest.raises(ValueError, match="room_name.*must not be empty"):
        create_task(kind, room_name="")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sip", "twilio"])
@pytest.mark.parametrize("options", [{}, {"room_name": None}], ids=["omitted", "none"])
async def test_default_room_name_used_when_omitted(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    options: dict[str, Any],
) -> None:
    task = create_task(kind, **options)
    mocks = _setup_dial_mocks(monkeypatch, task, caller_room_name="caller-123")

    with patch.dict(os.environ, _KEY_MODE_ENV):
        await task._dial_human_agent()

    expected_room = "caller-123-human-agent"
    ws_url, token = mocks.room.connect.call_args.args
    assert ws_url == "wss://example.test"
    payload = jwt.decode(token, _KEY_MODE_ENV["LIVEKIT_API_SECRET"], algorithms=["HS256"])
    assert payload["video"]["room"] == expected_room
    assert mocks.human_sess.start.call_args.kwargs["room_options"].delete_room_on_close is True
    if kind == "sip":
        assert mocks.create_sip_participant.call_args.args[0].room_name == expected_room
    else:
        assert mocks.connect_twilio_call.call_args.args[0].room_name == expected_room


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sip", "twilio"])
async def test_custom_room_name_used_for_consultation_and_origination(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    custom_room = "caller-123-consult-attempt-1"
    task = create_task(kind, room_name=custom_room)
    mocks = _setup_dial_mocks(monkeypatch, task, caller_room_name="caller-123")

    with patch.dict(os.environ, _KEY_MODE_ENV):
        await task._dial_human_agent()

    ws_url, token = mocks.room.connect.call_args.args
    assert ws_url == "wss://example.test"
    payload = jwt.decode(token, _KEY_MODE_ENV["LIVEKIT_API_SECRET"], algorithms=["HS256"])
    assert payload["video"]["room"] == custom_room
    assert mocks.human_sess.start.call_args.kwargs["room_options"].delete_room_on_close is True
    if kind == "sip":
        assert mocks.create_sip_participant.call_args.args[0].room_name == custom_room
    else:
        assert mocks.connect_twilio_call.call_args.args[0].room_name == custom_room


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sip", "twilio"])
async def test_caller_room_name_is_rejected_before_creating_room(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    task = create_task(kind, room_name="caller-123")
    mocks = _setup_dial_mocks(monkeypatch, task, caller_room_name="caller-123")

    with (
        patch.dict(os.environ, _KEY_MODE_ENV),
        pytest.raises(ValueError, match="room_name.*must differ from the caller room name"),
    ):
        await task._dial_human_agent()

    mocks.create_token.assert_not_awaited()
    mocks.room.connect.assert_not_awaited()
    if kind == "sip":
        mocks.create_sip_participant.assert_not_awaited()
    else:
        mocks.connect_twilio_call.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sip", "twilio"])
async def test_caller_room_name_rejected_in_on_enter_skips_hold_audio_and_dial(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    task = create_task(kind, room_name="caller-123")
    mocks = _setup_dial_mocks(monkeypatch, task, caller_room_name="caller-123")
    complete_spy = Mock(wraps=task.complete)
    monkeypatch.setattr(task, "complete", complete_spy)

    with patch.dict(os.environ, _KEY_MODE_ENV):
        await task.on_enter()

    assert task.done()
    complete_spy.assert_called_once()
    result = complete_spy.call_args.args[0]
    assert isinstance(result, ToolError)
    assert "could not dial human agent" in result.message
    mocks.bg_audio.start.assert_not_awaited()
    mocks.create_token.assert_not_awaited()
    mocks.room.connect.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sip", "twilio"])
async def test_distinct_room_names_across_retries_and_merge_from_custom_room(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    # First attempt fails when the consultation room disconnects; session shuts down cleanly.
    first_task = create_task(kind, room_name="caller-123-attempt-1")
    first_mocks = _setup_dial_mocks(monkeypatch, first_task, caller_room_name="caller-123")
    with patch.dict(os.environ, _KEY_MODE_ENV):
        first_task._human_agent_sess = await first_task._dial_human_agent()

    assert first_mocks.room.name == "caller-123-attempt-1"
    assert (
        first_mocks.human_sess.start.call_args.kwargs["room_options"].delete_room_on_close is True
    )
    first_task._on_human_agent_room_close(rtc.DisconnectReason.ROOM_DELETED)
    first_mocks.human_sess.shutdown.assert_called_once()

    # Second attempt uses a distinct consultation room and merges from that room to the caller.
    second_task = create_task(kind, room_name="caller-123-attempt-2")
    second_mocks = _setup_dial_mocks(monkeypatch, second_task, caller_room_name="caller-123")
    with patch.dict(os.environ, _KEY_MODE_ENV):
        second_task._human_agent_sess = await second_task._dial_human_agent()

    assert second_mocks.room.name == "caller-123-attempt-2"
    assert (
        second_mocks.human_sess.start.call_args.kwargs["room_options"].delete_room_on_close is True
    )
    await second_task._merge_calls()
    second_mocks.room.off.assert_called_once_with(
        "disconnected", second_task._on_human_agent_room_close
    )
    move_req = second_mocks.move_participant.call_args.args[0]
    assert move_req.room == "caller-123-attempt-2"
    assert move_req.destination_room == "caller-123"
