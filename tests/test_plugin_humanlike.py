"""Offline tests for Humanlike avatar sessions and the HTTP client."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from livekit.agents import Agent, APIConnectionError, APIConnectOptions, APIStatusError, Plugin
from livekit.plugins import humanlike
from livekit.plugins.humanlike import avatar as avatar_module
from livekit.plugins.humanlike.api import DEFAULT_API_URL, HumanlikeAPI

pytestmark = pytest.mark.unit

_OPTS = APIConnectOptions(max_retry=2, retry_interval=0.0, timeout=1.0)


def test_plugin_registered():
    assert "livekit.plugins.humanlike" in [p.title for p in Plugin.registered_plugins]


class TestConfig:
    @pytest.fixture(autouse=True)
    def _clear_env(self, monkeypatch):
        monkeypatch.delenv("HUMANLIKE_API_KEY", raising=False)
        monkeypatch.delenv("HUMANLIKE_API_URL", raising=False)

    def test_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("HUMANLIKE_API_KEY", "hk_live_env")
        assert humanlike.AvatarSession()._api_key == "hk_live_env"

    def test_api_key_argument_wins(self, monkeypatch):
        monkeypatch.setenv("HUMANLIKE_API_KEY", "hk_live_env")
        assert humanlike.AvatarSession(api_key="hk_live_arg")._api_key == "hk_live_arg"

    def test_missing_api_key_raises(self):
        with pytest.raises(humanlike.HumanlikeException):
            humanlike.AvatarSession()

    def test_publishable_key_is_refused(self):
        with pytest.raises(humanlike.HumanlikeException, match="publishable"):
            humanlike.AvatarSession(api_key="hk_pub_browser")

    def test_api_url(self, monkeypatch):
        assert humanlike.AvatarSession(api_key="k")._api_url == DEFAULT_API_URL
        monkeypatch.setenv("HUMANLIKE_API_URL", "https://staging.example")
        assert humanlike.AvatarSession(api_key="k")._api_url == "https://staging.example"

    def test_defaults(self):
        session = humanlike.AvatarSession(api_key="k")
        assert session._model == "humanlike/loco-1"
        assert session.avatar_identity == ""
        assert session.provider == "humanlike"


# -- HTTP client ---------------------------------------------------------------------------


class _Response:
    def __init__(self, status: int, body: Any = None) -> None:
        self.status = status
        self.ok = status < 400
        self._body = body

    async def text(self) -> str:
        return self._body if isinstance(self._body, str) else json.dumps(self._body)

    async def json(self, content_type: str | None = None) -> Any:
        if isinstance(self._body, str):
            return json.loads(self._body)
        return self._body

    async def __aenter__(self) -> _Response:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


class _ScriptedHTTP:
    """Answers each request with the next step of `script`; an exception is raised instead."""

    def __init__(self, script: list[Any]) -> None:
        self._script = list(script)
        self.calls: list[dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> _Response:
        self.calls.append({"method": method, "url": url, **kwargs})
        step = self._script.pop(0) if len(self._script) > 1 else self._script[0]
        if isinstance(step, BaseException):
            raise step
        return step


def _client(http: _ScriptedHTTP) -> HumanlikeAPI:
    return HumanlikeAPI(
        "hk_live_test",
        "http://humanlike.test/",
        session=http,  # type: ignore[arg-type]
        conn_options=_OPTS,
    )


class TestApiClient:
    async def test_create_session_sends_auth_and_body(self):
        http = _ScriptedHTTP([_Response(201, {"id": "as_1"})])

        view = await _client(http).create_session({"model": "humanlike/loco-1"}, timeout=5)

        assert view == {"id": "as_1"}
        call = http.calls[0]
        assert call["method"] == "POST"
        assert call["url"] == "http://humanlike.test/v1/avatar/sessions"
        assert call["json"] == {"model": "humanlike/loco-1"}
        assert call["headers"]["Authorization"] == "Bearer hk_live_test"
        assert call["headers"]["Idempotency-Key"]
        assert call["timeout"].total == 5

    async def test_client_error_is_not_retried_and_names_the_problem(self):
        body = {"error": {"code": "unknown_model", "message": 'Unknown model "anam/cara-5"'}}
        http = _ScriptedHTTP([_Response(400, body)])

        with pytest.raises(APIStatusError) as exc_info:
            await _client(http).create_session({}, timeout=5)

        assert len(http.calls) == 1
        assert exc_info.value.status_code == 400
        assert 'Unknown model "anam/cara-5" (unknown_model)' in str(exc_info.value)

    async def test_server_error_is_retried_with_the_same_idempotency_key(self):
        http = _ScriptedHTTP(
            [_Response(503, "busy"), _Response(503, "busy"), _Response(201, {"id": "as_1"})]
        )

        view = await _client(http).create_session({}, timeout=5)

        assert view["id"] == "as_1"
        assert len(http.calls) == 3
        assert len({c["headers"]["Idempotency-Key"] for c in http.calls}) == 1

    async def test_persistent_server_error_keeps_its_status(self):
        http = _ScriptedHTTP([_Response(502, "bad gateway")])

        with pytest.raises(APIStatusError) as exc_info:
            await _client(http).create_session({}, timeout=5)

        assert len(http.calls) == _OPTS.max_retry + 1
        assert exc_info.value.status_code == 502

    async def test_network_error_is_retried_and_chained(self):
        http = _ScriptedHTTP([aiohttp.ClientConnectionError("connection refused")])

        with pytest.raises(APIConnectionError) as exc_info:
            await _client(http).create_session({}, timeout=5)

        assert len(http.calls) == _OPTS.max_retry + 1
        assert isinstance(exc_info.value.__cause__, aiohttp.ClientConnectionError)

    async def test_malformed_success_body_is_not_retried(self):
        http = _ScriptedHTTP([_Response(201, "not json")])

        with pytest.raises(APIConnectionError) as exc_info:
            await _client(http).create_session({}, timeout=5)

        assert len(http.calls) == 1
        assert exc_info.value.retryable is False


class _LocalParticipant:
    def __init__(self, identity: str = "agent-1") -> None:
        self.identity = identity
        self.attributes: dict[str, str] = {}

    async def set_attributes(self, attributes: dict[str, str]) -> None:
        self.attributes.update(attributes)


class _Room:
    def __init__(self) -> None:
        self.local_participant = _LocalParticipant()
        self.connected = True

    def isconnected(self) -> bool:
        return self.connected


def _view(version=1, avatar_id=None, **overrides):
    return {
        "id": "as_test",
        "model": "humanlike/loco-1" if version else "humanlike/loco-0",
        "render_mode": "client",
        "status": "active",
        "max_ends_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        "transport": {"type": "external"},
        "render": {
            "renderer": "loco-1",
            "v": 1,
            "session": "as_test",
            ("head" if version else "avatar"): {
                "url": "https://example.org/head.zip",
                "id": avatar_id or "fixture",
                **({"version": version} if version else {}),
            },
            "expression_model": {"url": "https://example.org/model.onnx"},
        },
        **overrides,
    }


def _avatar(http, **kwargs):
    if "image_url" not in kwargs and kwargs.get("model") != "humanlike/homo-1":
        kwargs.setdefault("render", "client")
    return humanlike.AvatarSession(
        api_key="hk_live_test", http_session=http, conn_options=_OPTS, **kwargs
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"avatar_provider": "other"},
        {"voice_provider": "other"},
        {"voice_id": " "},
        {"voice_id": "a" * 129},
        {"languages": "el"},
        {"languages": []},
        {"languages": ["en", "not a tag"]},
        {"languages": ["el"] * 13},
        {"system_prompt": " "},
        {"system_prompt": "a" * 4001},
        {"model": "humanlike/loco-2"},
        {"model": "unknown"},
        {"avatar_id": " "},
    ],
)
def test_bad_configuration(kwargs):
    with pytest.raises(humanlike.HumanlikeException):
        _avatar(_ScriptedHTTP([]), **kwargs)


@pytest.mark.parametrize(
    ("version", "kwargs"),
    [
        (0, {"model": "humanlike/loco-0"}),
        (0, {"model": "humanlike/loco-0", "avatar_id": "minas_kontis_body"}),
        (1, {}),
        (1, {"avatar_id": "minas_kontis"}),
        (2, {"avatar_id": "minas_kontis_v2"}),
        (2, {"model": "humanlike/loco-1", "avatar_id": "minas_atrium"}),
        (2, {"avatar_id": "minas_webcam"}),
    ],
)
async def test_client_render(version, kwargs, monkeypatch):
    room = _Room()
    callbacks = []

    class Job:
        def add_shutdown_callback(self, callback):
            callbacks.append(callback)

    monkeypatch.setattr(avatar_module, "get_job_context", lambda required: Job())
    view = _view(version, kwargs.get("avatar_id"))
    http = _ScriptedHTTP([_Response(201, view), _Response(204)])
    avatar = _avatar(http, **kwargs)
    await avatar.start(object(), room=room)
    await avatar.wait_for_join()
    assert avatar.avatar_identity == "agent-1"
    assert avatar.session_id == "as_test"
    assert avatar.model == view["model"]
    expected = {"render": "client", "model": view["model"], "transport": {"type": "external"}}
    if "avatar_id" in kwargs:
        expected.setdefault("avatar", {})["id"] = kwargs["avatar_id"]
    assert http.calls[0]["json"] == expected
    assert (
        json.loads(room.local_participant.attributes[humanlike.ATTRIBUTE_RENDER]) == view["render"]
    )
    with pytest.raises(humanlike.HumanlikeException):
        await avatar.start(object(), room=room)
    await asyncio.gather(callbacks[0](), avatar.aclose())
    assert [call["method"] for call in http.calls] == ["POST", "DELETE"]
    assert http.calls[-1]["url"].endswith("/v1/avatar/sessions/as_test")
    assert room.local_participant.attributes[humanlike.ATTRIBUTE_RENDER] == ""
    assert avatar.render is None


@pytest.mark.parametrize(
    "bad",
    [
        {"render": None},
        {"model": "humanlike/loco-2"},
        {"status": "ended"},
        {"render_mode": "video"},
        {"render": {"session": "as_other"}},
    ],
)
async def test_unusable_session_ended(bad):
    http = _ScriptedHTTP([_Response(201, _view(**bad)), _Response(204)])
    room = _Room()
    with pytest.raises(humanlike.HumanlikeException):
        await _avatar(http).start(object(), room)
    assert [call["method"] for call in http.calls] == ["POST", "DELETE"]
    assert not room.local_participant.attributes


@pytest.mark.parametrize("kwargs", [{"avatar_id": "minas_atrium"}, {"avatar_id": "minas_webcam"}])
async def test_wrong_head_ends_session_before_publishing(kwargs):
    http = _ScriptedHTTP([_Response(201, _view()), _Response(204)])
    room = _Room()
    with pytest.raises(humanlike.HumanlikeException):
        await _avatar(http, **kwargs).start(object(), room)
    assert [call["method"] for call in http.calls] == ["POST", "DELETE"]
    assert not room.local_participant.attributes


async def test_expiry_clears_attribute():
    http = _ScriptedHTTP(
        [_Response(201, _view(max_ends_at="2020-01-01T00:00:00Z")), _Response(204)]
    )
    room = _Room()
    avatar = _avatar(http)
    await avatar.start(object(), room)
    for _ in range(5):
        await asyncio.sleep(0)
    assert avatar.session_id is None
    assert room.local_participant.attributes[humanlike.ATTRIBUTE_RENDER] == ""
    assert http.calls[-1]["method"] == "DELETE"


async def test_cancellation_during_publish_ends_session():
    http = _ScriptedHTTP([_Response(201, _view()), _Response(204)])
    room = _Room()

    async def cancel(attributes):
        if attributes[humanlike.ATTRIBUTE_RENDER]:
            raise asyncio.CancelledError

    room.local_participant.set_attributes = cancel
    with pytest.raises(asyncio.CancelledError):
        await _avatar(http).start(object(), room)
    assert http.calls[-1]["method"] == "DELETE"


async def test_disconnected_or_busy_room_never_billed():
    room = _Room()
    http = _ScriptedHTTP([])
    room.connected = False
    with pytest.raises(humanlike.HumanlikeException):
        await _avatar(http).start(object(), room)
    room.connected = True
    room.local_participant.attributes[humanlike.ATTRIBUTE_RENDER] = "existing"
    with pytest.raises(humanlike.HumanlikeException):
        await _avatar(http).start(object(), room)
    assert not http.calls
    assert room.local_participant.attributes[humanlike.ATTRIBUTE_RENDER] == "existing"


async def test_old_session_does_not_clear_new_attribute():
    http = _ScriptedHTTP([_Response(201, _view()), _Response(204)])
    room = _Room()
    avatar = _avatar(http)
    await avatar.start(object(), room)
    room.local_participant.attributes[humanlike.ATTRIBUTE_RENDER] = "replacement"
    await avatar.aclose()
    assert room.local_participant.attributes[humanlike.ATTRIBUTE_RENDER] == "replacement"
    assert http.calls[-1]["method"] == "DELETE"


async def test_invalid_expiry_ends_session_before_publish():
    http = _ScriptedHTTP([_Response(201, _view(max_ends_at=None)), _Response(204)])
    room = _Room()
    with pytest.raises(humanlike.HumanlikeException, match="expiry"):
        await _avatar(http).start(object(), room)
    assert not room.local_participant.attributes.get(humanlike.ATTRIBUTE_RENDER)
    assert http.calls[-1]["method"] == "DELETE"


_STUDIO_ID = "av_13178e49-a184-4f66-97c3-478650630665"


@pytest.mark.parametrize(
    ("provider", "override", "use_saved", "expected"),
    [
        ("Azure TTS", None, True, {"voice": "el-GR-AthinaNeural"}),
        ("Cartesia", "custom", True, {"voice": "custom"}),
        ("ElevenLabs", "newvoice", True, {"voice_id": "newvoice"}),
        ("Unknown", None, False, {}),
    ],
)
async def test_studio_id_and_voice(provider, override, use_saved, expected):

    settings = {}
    session = SimpleNamespace(
        tts=SimpleNamespace(provider=provider, update_options=settings.update)
    )
    room = _Room()
    view = _view(
        2, "minas_atrium", audio={"voice": {"provider": "azure", "id": "el-GR-AthinaNeural"}}
    )
    view["avatar_id"] = _STUDIO_ID
    http = _ScriptedHTTP([_Response(201, view), _Response(204)])
    avatar = _avatar(http, avatar_id=_STUDIO_ID, voice_id=override, use_saved_voice=use_saved)
    await avatar.start(session, room)
    assert settings == expected
    assert http.calls[0]["json"]["avatar"] == {"id": _STUDIO_ID}
    published = room.local_participant.attributes[avatar_module.ATTRIBUTE_RENDER]
    assert "minas_atrium" in published and "Athina" not in published and _STUDIO_ID not in published
    await avatar.aclose()


@pytest.mark.parametrize("bad_id", [False, True])
async def test_invalid_studio_binding_closes_metered_session(bad_id):

    view = _view(
        1, "minas_kontis", audio={"voice": {"provider": "azure", "id": "el-GR-AthinaNeural"}}
    )
    view["avatar_id"] = "av_other" if bad_id else _STUDIO_ID
    http = _ScriptedHTTP([_Response(201, view), _Response(204)])
    session = SimpleNamespace(
        tts=SimpleNamespace(
            provider="Cartesia", update_options=lambda **_: pytest.fail("unexpected change")
        )
    )
    room = _Room()
    with pytest.raises(
        humanlike.HumanlikeException, match="Studio avatar ID" if bad_id else "TTS provider"
    ):
        await _avatar(http, avatar_id=_STUDIO_ID).start(session, room)
    assert http.calls[-1]["method"] == "DELETE"
    assert not room.local_participant.attributes.get(avatar_module.ATTRIBUTE_RENDER)


async def test_catalog_head_voice_does_not_need_a_saved_profile():

    settings = {}
    session = SimpleNamespace(
        tts=SimpleNamespace(provider="ElevenLabs", update_options=settings.update)
    )
    http = _ScriptedHTTP([_Response(201, _view(1, "minas_kontis")), _Response(204)])
    avatar = _avatar(http, avatar_id="minas_kontis", voice_id="myvoice")
    await avatar.start(session, _Room())
    assert settings == {"voice_id": "myvoice"}
    await avatar.aclose()


@pytest.mark.parametrize("old", ["version", "avatar_version"])
def test_removed_head_selectors(old):
    with pytest.raises(TypeError, match=old):
        _avatar(_ScriptedHTTP([]), **{old: 2})


@pytest.mark.parametrize("languages", [["el-GR"], ["en-US", "el-GR"]])
async def test_inline_agent_settings_with_no_id(languages):

    settings = {}
    session = SimpleNamespace(
        tts=SimpleNamespace(provider="Azure TTS", update_options=settings.update)
    )
    agent = Agent(instructions="Keep customer data private.")
    http = _ScriptedHTTP([_Response(201, _view(1, "minas_kontis")), _Response(204)])
    avatar = _avatar(
        http,
        avatar_provider="humanlike",
        voice_provider="azure",
        voice_id="el-GR-AthinaNeural",
        system_prompt="Answer in one sentence.",
        languages=languages,
    )
    room = _Room()
    await avatar.start(session, room, agent=agent)
    assert agent.instructions.startswith("Keep customer data private.\n\nAnswer in one sentence.")
    assert all(lang in agent.instructions for lang in languages)
    assert settings == {
        "voice": "el-GR-AthinaNeural",
        **({"language": "el-GR"} if len(languages) == 1 else {}),
    }
    assert "avatar" not in http.calls[0]["json"]
    sent = json.dumps([http.calls[0]["json"], room.local_participant.attributes])
    assert "sentence" not in sent and "Athina" not in sent and "el-GR" not in sent
    await avatar.aclose()


async def test_inline_instructions_require_an_agent_before_metering():
    http = _ScriptedHTTP([])
    with pytest.raises(humanlike.HumanlikeException, match="agent=agent"):
        await _avatar(http, system_prompt="Hello").start(object(), _Room())
    assert not http.calls


@pytest.mark.parametrize("override", [True, False])
async def test_saved_settings_are_applied_only_to_an_explicit_agent(override):
    preferences = {"languages": ["el", "en"], "system_prompt": "Studio prompt"}
    view = _view(2, "minas_atrium", agent=preferences)
    view["avatar_id"] = _STUDIO_ID
    http = _ScriptedHTTP([_Response(201, view), _Response(204)])
    agent = Agent(instructions="Base.")
    avatar = _avatar(
        http,
        avatar_id=_STUDIO_ID,
        **({"system_prompt": "Custom", "languages": ["es"]} if override else {}),
    )
    room = _Room()
    await avatar.start(object(), room, agent=agent)
    assert (
        ("Custom" in agent.instructions and "in es" in agent.instructions)
        if override
        else ("Studio prompt" in agent.instructions and "el, en" in agent.instructions)
    )
    assert ("Studio prompt" in agent.instructions) != override
    assert "Studio prompt" not in str(room.local_participant.attributes)
    await avatar.aclose()


async def test_mismatched_inline_provider_does_not_change_agent():

    session = SimpleNamespace(tts=SimpleNamespace(provider="Cartesia"))
    agent = Agent(instructions="Original")
    http = _ScriptedHTTP([_Response(201, _view()), _Response(204)])
    avatar = _avatar(http, voice_provider="azure", voice_id="test", system_prompt="Ignored")
    with pytest.raises(humanlike.HumanlikeException, match="TTS provider"):
        await avatar.start(session, _Room(), agent=agent)
    assert agent.instructions == "Original"
    assert http.calls[-1]["method"] == "DELETE"


@pytest.mark.parametrize("pass_agent", [True, False])
async def test_studio_instructions_can_be_ignored(pass_agent):
    view = _view(1, "minas_kontis", agent={"system_prompt": "Do not apply", "languages": ["en"]})
    view["avatar_id"] = _STUDIO_ID
    agent = Agent(instructions="Unchanged.")
    http = _ScriptedHTTP([_Response(201, view), _Response(204)])
    avatar = _avatar(http, avatar_id=_STUDIO_ID, use_saved_instructions=not pass_agent)
    await avatar.start(object(), _Room(), agent=agent if pass_agent else None)
    assert agent.instructions == "Unchanged."
    await avatar.aclose()


_PHOTO = "https://example.test/portrait.jpg?ref=private"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"image_url": ""},
        {"image_url": "http://example.test/photo.png"},
        {"image_url": "https://example.test"},
        {"image_url": "https://user:pass@example.test/photo"},
        {"image_url": _PHOTO, "avatar_id": "minas_kontis"},
        {"image_url": _PHOTO, "model": "humanlike/loco-1"},
        {"model": "humanlike/homo-1", "avatar_id": "minas_kontis"},
        {"model": "humanlike/homo-1"},
    ],
)
def test_bad_photo_configuration(kwargs):
    with pytest.raises(humanlike.HumanlikeException):
        _avatar(_ScriptedHTTP([]), **kwargs)


async def test_shortcut_gets_room_and_closes_via_job(monkeypatch):

    callbacks = []
    job = SimpleNamespace(room=_Room(), add_shutdown_callback=callbacks.append)
    monkeypatch.setattr(avatar_module, "get_job_context", lambda required=True: job)
    http = _ScriptedHTTP([_Response(201, _view(2, "minas_atrium")), _Response(204)])
    avatar = await humanlike.start_avatar(
        object(), render="client", api_key="local", avatar_id="minas_atrium", http_session=http
    )
    assert avatar.model == "humanlike/loco-1"
    assert http.calls[0]["json"]["avatar"] == {"id": "minas_atrium"}
    await callbacks[0]()
    assert avatar.session_id is None


async def test_job_owns_positional_avatar_without_a_handle(monkeypatch):

    callbacks = []
    job = SimpleNamespace(room=_Room(), add_shutdown_callback=callbacks.append)
    monkeypatch.setattr(avatar_module, "get_job_context", lambda required=True: job)
    http = _ScriptedHTTP([_Response(201, _view(2, "minas_atrium")), _Response(204)])

    await humanlike.start_avatar(
        object(), "minas_atrium", render="client", api_key="local", http_session=http
    )
    assert http.calls[0]["json"]["avatar"] == {"id": "minas_atrium"}
    assert job.room.local_participant.attributes[humanlike.ATTRIBUTE_RENDER]
    await callbacks[0]()
    assert not job.room.local_participant.attributes.get(humanlike.ATTRIBUTE_RENDER)
    assert [r["method"] for r in http.calls] == ["POST", "DELETE"]


@pytest.mark.parametrize(
    ("source", "options"),
    [
        ("", {}),
        ("http://example.test/portrait.jpg?ref=private", {}),
        ("https://private@example.test/portrait.jpg", {}),
        (_PHOTO, {"avatar_id": "minas_atrium"}),
        ("minas_atrium", {"image_url": _PHOTO}),
    ],
)
async def test_invalid_or_duplicate_source_is_rejected_before_start(source, options):
    http = _ScriptedHTTP([])
    with pytest.raises(humanlike.HumanlikeException) as exc:
        await humanlike.start_avatar(object(), source, api_key="test", http_session=http, **options)
    assert "private" not in str(exc.value)
    assert not http.calls


@pytest.fixture
def publisher(monkeypatch):
    participant = MagicMock(identity="avatar-worker")
    participant.token = AsyncMock(return_value="livekit-private")
    participant.connect = AsyncMock()
    participant.aclose = AsyncMock()
    monkeypatch.setattr(avatar_module, "VideoParticipant", lambda *_: participant)
    monkeypatch.setattr(avatar_module, "video_runtime", lambda: object())
    return participant


def _photo_view(**overrides):
    view = _view(
        model="humanlike/homo-1",
        render_mode="video",
        render=None,
        transport={
            "type": "rooms",
            "viewer_token": "secret",
            "agent_url": "wss://example.test/brain",
        },
    )
    view.update(overrides)
    return view


@pytest.mark.parametrize(
    ("args", "options"),
    [
        ((_PHOTO,), {}),
        ((), {"image_url": _PHOTO}),
        ((), {"model": "humanlike/homo-1", "avatar_id": _STUDIO_ID}),
    ],
)
async def test_photo_and_saved_image_are_private(monkeypatch, publisher, args, options):

    monkeypatch.setattr(avatar_module, "video_runtime", lambda: object())
    bridge = AsyncMock()
    monkeypatch.setattr(avatar_module, "RoomsBridge", lambda *_: bridge)
    session = SimpleNamespace(output=SimpleNamespace(audio=None))
    room = _Room()
    saved = "avatar_id" in options
    view = _photo_view(avatar_id=_STUDIO_ID) if saved else _photo_view()
    http = _ScriptedHTTP([_Response(201, view), _Response(204)])
    avatar = await humanlike.start_avatar(
        session, *args, room=room, http_session=http, api_key="test", **options
    )
    assert http.calls[0]["json"] == {
        "model": "humanlike/homo-1",
        "render": "video",
        "transport": {"type": "rooms"},
        "avatar": {"id": _STUDIO_ID} if saved else {"image_url": _PHOTO},
    }
    assert json.loads(room.local_participant.attributes[humanlike.ATTRIBUTE_RENDER]) == {
        "renderer": "video",
        "participant": publisher.identity,
        "v": 1,
        "session": "as_test",
    }
    bridge.connect.assert_awaited_once_with(view["transport"])
    await avatar.aclose()
    await avatar.aclose()
    bridge.aclose.assert_awaited_once()
    assert [r["method"] for r in http.calls] == ["POST", "DELETE"]


async def test_missing_video_runtime_fails_before_billing(monkeypatch):
    def missing():
        raise humanlike.HumanlikeException("Install [photo]")

    monkeypatch.setattr(avatar_module, "video_runtime", missing)
    http = _ScriptedHTTP([])
    with pytest.raises(humanlike.HumanlikeException, match="Install"):
        await _avatar(http, image_url=_PHOTO).start(object(), _Room())
    assert not http.calls


@pytest.mark.parametrize("failure", [asyncio.TimeoutError(), RuntimeError("secret")])
async def test_photo_connection_failure_ends_session_and_redacts_urls(
    monkeypatch, publisher, failure
):

    bridge = AsyncMock()
    bridge.connect.side_effect = failure
    monkeypatch.setattr(avatar_module, "video_runtime", lambda: object())
    monkeypatch.setattr(avatar_module, "RoomsBridge", lambda *_: bridge)
    session = SimpleNamespace(output=SimpleNamespace(audio=None))
    http = _ScriptedHTTP([_Response(201, _photo_view()), _Response(204)])
    room = _Room()
    with pytest.raises(humanlike.HumanlikeException, match="video") as exc:
        await _avatar(http, image_url=_PHOTO).start(session, room)
    assert "secret" not in str(exc.value)
    bridge.aclose.assert_awaited_once()
    assert not room.local_participant.attributes.get(humanlike.ATTRIBUTE_RENDER)
    assert http.calls[-1]["method"] == "DELETE"


@pytest.mark.parametrize(
    ("model", "prefix"), [("humanlike/homo-1", "flashhead"), ("humanlike/loco-1", "loco1")]
)
def test_selects_only_named_face_tracks(model, prefix):
    from livekit.plugins.humanlike._rooms import _face_tracks

    tracks = [
        {"mid": "0", "trackName": f"{prefix}-video", "kind": "video", "participantId": "face"},
        {"mid": "1", "trackName": f"{prefix}-voice", "kind": "audio", "participantId": "face"},
        {"mid": "2", "trackName": f"{prefix}-voice", "kind": "audio", "participantId": "other"},
    ]
    join = {
        "others": [{"id": "face", "identity": f"{prefix}-avatar"}],
        "sub": {"pull": {"tracks": tracks, "offer": {"type": "offer"}}},
    }
    assert _face_tracks(join, model) == {"video": "0", "audio": "1"}
    tracks.append({**tracks[0], "mid": "3"})
    with pytest.raises(humanlike.HumanlikeException):
        _face_tracks(join, model)
    tracks.pop()
    tracks.pop(1)
    with pytest.raises(humanlike.HumanlikeException):
        _face_tracks(join, model)


def _catalog(avatar_id, modes, model="humanlike/loco-1"):
    return _Response(200, {"data": [{"id": avatar_id, "model": model, "render_modes": modes}]})


async def test_default_loco_video_uses_distinct_linked_publisher(monkeypatch, publisher):
    agent_room = _Room()
    session = SimpleNamespace(output=SimpleNamespace(audio=None))
    bridge = AsyncMock()
    factory = MagicMock(return_value=bridge)
    monkeypatch.setattr(avatar_module, "RoomsBridge", factory)
    view = _photo_view(model="humanlike/loco-1", avatar_id="minas_kontis")
    http = _ScriptedHTTP(
        [_catalog("minas_kontis", ["client", "video"]), _Response(201, view), _Response(204)]
    )
    avatar = await humanlike.start_avatar(
        session, "minas_kontis", room=agent_room, api_key="test", http_session=http
    )
    assert http.calls[0]["url"].endswith("/v1/avatar/avatars")
    assert http.calls[1]["json"] == {
        "model": "humanlike/loco-1",
        "render": "video",
        "transport": {"type": "rooms"},
        "avatar": {"id": "minas_kontis"},
    }
    assert avatar.avatar_identity == publisher.identity != agent_room.local_participant.identity
    assert avatar.render_mode == "video" and avatar.render is None
    publisher.connect.assert_awaited_once_with("livekit-private")
    factory.assert_called_once_with(
        http, publisher.room, session, avatar._expire, "humanlike/loco-1"
    )
    bridge.connect.assert_awaited_once_with(view["transport"])
    marker = json.loads(agent_room.local_participant.attributes[humanlike.ATTRIBUTE_RENDER])
    assert marker == {
        "renderer": "video",
        "v": 1,
        "session": "as_test",
        "participant": publisher.identity,
    }
    avatar._expire()
    await avatar._closing
    await avatar.aclose()
    assert avatar.avatar_identity == "" and avatar.render_mode is None
    publisher.aclose.assert_awaited_once()
    bridge.aclose.assert_awaited_once()
    assert [r["method"] for r in http.calls] == ["GET", "POST", "DELETE"]


async def test_catalog_client_only_needs_no_video_runtime(monkeypatch):
    monkeypatch.setattr(avatar_module, "video_runtime", lambda: pytest.fail("video runtime loaded"))
    http = _ScriptedHTTP(
        [
            _catalog("minas_atrium", ["client"]),
            _Response(201, _view(2, "minas_atrium")),
            _Response(204),
        ]
    )
    avatar = await humanlike.start_avatar(
        object(), "minas_atrium", room=_Room(), api_key="test", http_session=http
    )
    assert avatar.render_mode == "client" and avatar.avatar_identity == "agent-1"
    assert http.calls[1]["json"]["transport"] == {"type": "external"}
    await avatar.aclose()


@pytest.mark.parametrize(
    ("code", "model", "mode"),
    [
        ("missing_head", "humanlike/homo-1", "video"),
        ("render_unsupported", "humanlike/loco-1", "client"),
    ],
)
async def test_saved_id_resolves_once_before_billing(monkeypatch, publisher, code, model, mode):
    monkeypatch.setattr(avatar_module, "RoomsBridge", lambda *_: AsyncMock())
    view = _photo_view() if mode == "video" else _view(2, "minas_atrium")
    view["avatar_id"] = _STUDIO_ID
    http = _ScriptedHTTP(
        [_Response(422, {"error": {"code": code}}), _Response(201, view), _Response(204)]
    )
    session = SimpleNamespace(output=SimpleNamespace(audio=None))
    avatar = await humanlike.start_avatar(
        session, _STUDIO_ID, room=_Room(), api_key="test", http_session=http
    )
    assert avatar.model == model and avatar.render_mode == mode
    assert http.calls[0]["json"]["render"] == "video"
    assert http.calls[1]["json"]["model"] == model
    assert http.calls[1]["json"]["avatar"] == {"id": _STUDIO_ID}
    if mode == "client":
        publisher.connect.assert_not_awaited()
    await avatar.aclose()
    assert [r["method"] for r in http.calls] == ["POST", "POST", "DELETE"]


@pytest.mark.parametrize(
    ("render", "status", "code"),
    [
        ("video", 422, "render_unsupported"),
        ("auto", 402, "insufficient_credits"),
        ("auto", 422, "other_error"),
        ("auto", 403, "missing_head"),
    ],
)
async def test_never_silently_change_explicit_video_or_bypass_errors(
    publisher, render, status, code
):
    http = _ScriptedHTTP([_Response(status, {"error": {"code": code}})])
    session = SimpleNamespace(output=SimpleNamespace(audio=None))
    with pytest.raises(APIStatusError):
        await _avatar(http, avatar_id=_STUDIO_ID, render=render).start(session, _Room())
    assert len(http.calls) == 1
    publisher.connect.assert_not_awaited()


async def test_wrong_video_avatar_never_published(publisher):
    http = _ScriptedHTTP(
        [_Response(201, _photo_view(model="humanlike/loco-1", avatar_id="wrong")), _Response(204)]
    )
    with pytest.raises(humanlike.HumanlikeException, match="avatar ID"):
        await _avatar(http, avatar_id="minas_kontis", render="video").start(
            SimpleNamespace(output=SimpleNamespace(audio=None)), _Room()
        )
    publisher.connect.assert_not_awaited()
    assert [r["method"] for r in http.calls] == ["POST", "DELETE"]


@pytest.mark.parametrize("context", [None, SimpleNamespace()])
async def test_video_token_without_job_issuer(monkeypatch, context):
    from livekit.plugins.humanlike import _participant

    monkeypatch.setattr(_participant, "get_job_context", lambda required: context)
    monkeypatch.setattr(_participant.rtc, "Room", MagicMock)
    monkeypatch.setenv("LIVEKIT_URL", "ws://localhost:7880")
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
    agent = SimpleNamespace(name="demo", local_participant=SimpleNamespace(identity="agent"))
    participant = _participant.VideoParticipant(agent, MagicMock())
    with pytest.raises(humanlike.HumanlikeException, match="LIVEKIT_API_SECRET"):
        await participant.token()

    monkeypatch.setenv("LIVEKIT_API_KEY", "local-test")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "test-only" * 5)
    claims = _participant.api.TokenVerifier().verify(await participant.token())
    assert claims.identity == participant.identity
    assert claims.attributes == {"lk.publish_on_behalf": "agent"}
    assert claims.video.room == agent.name and claims.video.room_join
    assert claims.video.can_publish_sources == ["camera", "microphone"]
    assert not claims.video.can_subscribe and not claims.video.can_publish_data


async def test_worker_disconnect_and_token_scope(monkeypatch):
    from livekit.plugins.humanlike import _participant

    monkeypatch.setenv("LIVEKIT_URL", "ws://localhost:7880")
    job = SimpleNamespace(create_participant_token=AsyncMock(return_value="worker-token"))
    monkeypatch.setattr(_participant, "get_job_context", lambda required: job)
    agent = MagicMock(name="room")
    agent.name = "my-room"
    agent.local_participant.identity = "agent"
    worker = MagicMock()
    worker.name = agent.name
    worker.connect, worker.disconnect = AsyncMock(), AsyncMock()
    monkeypatch.setattr(_participant.rtc, "Room", lambda: worker)
    lost = MagicMock()
    participant = _participant.VideoParticipant(agent, lost)
    worker.local_participant.identity = participant.identity
    await participant.connect(await participant.token())
    args = job.create_participant_token.call_args.kwargs
    assert args["identity"] == participant.identity != "agent" and args["kind"] == "agent"
    assert args["attributes"] == {"lk.publish_on_behalf": "agent"}
    grants = args["grants"]
    assert grants.room == agent.name and grants.room_join and grants.can_publish
    assert grants.can_publish_sources == ["camera", "microphone"]
    assert not grants.can_subscribe and not grants.can_publish_data
    assert not worker.connect.call_args.kwargs["options"].auto_subscribe
    worker.on.call_args.args[1]("left")
    lost.assert_called_once()
    await participant.aclose()
    await participant.aclose()
    worker.disconnect.assert_awaited_once()
    agent.disconnect.assert_not_called()


async def test_video_rejects_existing_output_before_billing(publisher):
    http = _ScriptedHTTP([])
    session = SimpleNamespace(output=SimpleNamespace(audio=object()))
    with pytest.raises(humanlike.HumanlikeException, match="audio output"):
        await _avatar(http, render="video").start(session, _Room())
    assert not http.calls


@pytest.mark.parametrize("render", ["other", True, None])
def test_bad_render_mode(render):
    with pytest.raises(humanlike.HumanlikeException, match="render"):
        humanlike.AvatarSession(api_key="test", render=render)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"render": "client", "image_url": _PHOTO},
        {"render": "video", "model": "humanlike/loco-0"},
    ],
)
def test_reject_incompatible_render_modes(kwargs):
    with pytest.raises(humanlike.HumanlikeException, match="requires"):
        humanlike.AvatarSession(api_key="test", **kwargs)


async def test_failure_to_join_livekit_closes_only_the_worker(publisher):
    publisher.connect.side_effect = RuntimeError("private worker token")
    room = _Room()
    http = _ScriptedHTTP([_Response(201, _photo_view()), _Response(204)])
    with pytest.raises(humanlike.HumanlikeException, match="connect") as exc:
        await _avatar(http, image_url=_PHOTO).start(
            SimpleNamespace(output=SimpleNamespace(audio=None)), room
        )
    assert "private" not in str(exc.value)
    publisher.aclose.assert_awaited_once()
    assert room.isconnected()
    assert not room.local_participant.attributes.get(humanlike.ATTRIBUTE_RENDER)
    assert [r["method"] for r in http.calls] == ["POST", "DELETE"]


async def test_cancel_startup_clears_link_and_stops_metering(publisher):
    publisher.connect.side_effect = asyncio.CancelledError
    room = _Room()
    http = _ScriptedHTTP([_Response(201, _photo_view()), _Response(204)])
    with pytest.raises(asyncio.CancelledError):
        await _avatar(http, image_url=_PHOTO).start(
            SimpleNamespace(output=SimpleNamespace(audio=None)), room
        )
    publisher.aclose.assert_awaited_once()
    assert not room.local_participant.attributes.get(humanlike.ATTRIBUTE_RENDER)
    assert [r["method"] for r in http.calls] == ["POST", "DELETE"]
