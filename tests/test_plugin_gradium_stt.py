"""Tests for Gradium STT plugin configuration and behavior."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock, patch

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import APIConnectOptions, APIStatusError
from livekit.agents.stt import SpeechEventType

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

# no retries: the tests assert on the behaviour of the single attempt
CONN_OPTS = APIConnectOptions(max_retry=0, timeout=5)
SAMPLE_RATE = 24000
VAD_HORIZONS = (0.5, 1.0, 2.0, 3.0)

READY = {
    "type": "ready",
    "request_id": "req",
    "model_name": "default",
    "sample_rate": SAMPLE_RATE,
    "frame_size": 1920,
    "delay_in_frames": 3,
}
EOS = {"type": "end_of_stream"}
SILENT = (0.99,) * len(VAD_HORIZONS)
# the reply to the flush of a stream's first VAD trip
FLUSHED = {"type": "flushed", "flush_id": 1}


def _text(text: str, start_s: float = 0.0) -> dict[str, Any]:
    return {"type": "text", "text": text, "start_s": start_s}


def _vad_step(idx: int, probs: tuple[float, ...]) -> dict[str, Any]:
    return {
        "type": "step",
        "step_idx": idx,
        "step_duration_s": 0.08,
        "total_duration_s": idx * 0.08,
        "vad": [
            {"horizon_s": h, "inactivity_prob": p}
            for h, p in zip(VAD_HORIZONS, probs, strict=False)
        ],
    }


@dataclass
class _Msg:
    type: Any
    data: Any = None
    extra: Any = None


class FakeWebSocket:
    """Scripted server side.

    `frames` are replayed in order (JSON dicts as TEXT, the string "close" as a CLOSE frame
    with `close_code`). Once exhausted, receive() blocks until the client sends
    end_of_stream, then replays `after_eos`, by default the server's EOS and a normal close.
    """

    def __init__(
        self,
        frames: list[Any],
        *,
        after_eos: list[Any] | None = None,
        close_code: int = 1000,
        fail_send_on: str | None = None,
    ) -> None:
        self._frames = list(frames)
        self._after_eos = [EOS, "close"] if after_eos is None else list(after_eos)
        self.close_code = close_code
        self._fail_send_on = fail_send_on
        self.sent: list[dict[str, Any]] = []
        self._client_eos = asyncio.Event()

    async def send_str(self, data: str) -> None:
        msg = json.loads(data)
        if msg.get("type") == self._fail_send_on:
            self._client_eos.set()
            raise aiohttp.ClientConnectionResetError("Cannot write to closing transport")
        self.sent.append(msg)
        if msg.get("type") == "end_of_stream":
            self._client_eos.set()

    async def ping(self) -> None:
        pass

    async def receive(self, timeout: float | None = None) -> _Msg:
        if not self._frames:
            await self._client_eos.wait()
            self._frames, self._after_eos = self._after_eos, []
            if not self._frames:
                return _Msg(aiohttp.WSMsgType.CLOSED)
        frame = self._frames.pop(0)
        if frame == "close":
            return _Msg(aiohttp.WSMsgType.CLOSE, self.close_code, "")
        return _Msg(aiohttp.WSMsgType.TEXT, json.dumps(frame))

    async def close(self) -> bool:
        return True


class FakeSession:
    def __init__(self, ws: FakeWebSocket) -> None:
        self.ws = ws
        self.connects: list[tuple[str, dict[str, Any]]] = []

    async def ws_connect(self, url: str, **kwargs: Any) -> FakeWebSocket:
        self.connects.append((url, kwargs))
        return self.ws


def _make_stt(
    frames: list[Any],
    *,
    after_eos: list[Any] | None = None,
    fail_send_on: str | None = None,
    **kwargs: Any,
):
    from livekit.plugins.gradium import STT

    ws = FakeWebSocket(frames, after_eos=after_eos, fail_send_on=fail_send_on)
    session = FakeSession(ws)
    stt = STT(api_key="test-key", http_session=session, **kwargs)  # type: ignore[arg-type]
    return stt, session, ws


def _audio_frame(duration_s: float = 0.08) -> rtc.AudioFrame:
    return rtc.AudioFrame.create(
        sample_rate=SAMPLE_RATE,
        num_channels=1,
        samples_per_channel=int(SAMPLE_RATE * duration_s),
    )


async def _collect_until(stream, predicate, timeout: float = 3.0) -> list[Any]:
    """Drain events until `predicate` matches or the stream ends."""
    events: list[Any] = []

    async def _drain() -> None:
        async for ev in stream:
            events.append(ev)
            if predicate(ev):
                return

    await asyncio.wait_for(_drain(), timeout)
    return events


@pytest.mark.parametrize("stop_s", [0.4, 0.0, None])
async def test_endpoint_uses_end_text_timing(monkeypatch, stop_s):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import aiohttp

    from livekit.agents import stt
    from livekit.plugins.gradium import stt as gradium_stt

    messages = asyncio.Queue()

    def send(data):
        messages.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(data), ""))

    send({"type": "text", "text": "hello", "start_s": 0.1})
    if stop_s is not None:
        send({"type": "end_text", "stop_s": stop_s})
    send({"type": "step", "vad": [{}, {}, {"inactivity_prob": 1.0}]})
    send({"type": "flushed", "flush_id": 1})
    send({"type": "text", "text": "again", "start_s": 1.0})
    send({"type": "step", "vad": [{}, {}, {"inactivity_prob": 1.0}]})
    send({"type": "flushed", "flush_id": 2})
    ws = SimpleNamespace(receive=messages.get, send_str=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(gradium_stt.SpeechStream, "_connect_ws", AsyncMock(return_value=ws))
    provider = gradium_stt.STT(api_key="test-key", http_session=SimpleNamespace())
    stream = provider.stream()
    stream.start_time_offset = 7.0
    endpoints = 0
    try:
        async with asyncio.timeout(2):
            async for event in stream:
                if event.type == stt.SpeechEventType.END_OF_SPEECH:
                    endpoints += 1
                    if endpoints == 1 and stop_s:
                        assert event.alternatives[0].end_time == pytest.approx(7.4)
                    else:
                        assert event.alternatives == []
                    if endpoints == 2:
                        break
            else:
                pytest.fail("missing endpoint")
    finally:
        await stream.aclose()
        await provider.aclose()


async def test_server_log_frames_are_logged_at_their_level(monkeypatch, caplog):
    import logging
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    import aiohttp

    from livekit.agents import stt
    from livekit.plugins.gradium import stt as gradium_stt

    messages = asyncio.Queue()
    for data in (
        {"type": "log", "level": "warning", "message": "delay_in_tokens is deprecated"},
        {"type": "log", "level": "info", "message": "fyi"},
        {"type": "log", "level": "unheard-of", "message": "odd"},
        {"type": "text", "text": "hello", "start_s": 0.1},
    ):
        messages.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(data), ""))
    ws = SimpleNamespace(receive=messages.get, send_str=AsyncMock(), close=AsyncMock())
    monkeypatch.setattr(gradium_stt.SpeechStream, "_connect_ws", AsyncMock(return_value=ws))
    provider = gradium_stt.STT(api_key="test-key", http_session=SimpleNamespace())
    stream = provider.stream()
    try:
        with caplog.at_level(logging.DEBUG, logger="livekit.plugins.gradium"):
            async with asyncio.timeout(2):
                async for event in stream:
                    if event.type == stt.SpeechEventType.INTERIM_TRANSCRIPT:
                        break
    finally:
        await stream.aclose()
        await provider.aclose()

    diagnostics = [
        (r.levelno, getattr(r, "lk.pii.message"))
        for r in caplog.records
        if r.getMessage() == "received a Gradium diagnostic"
    ]
    assert (logging.WARNING, "delay_in_tokens is deprecated") in diagnostics
    assert (logging.INFO, "fyi") in diagnostics
    # a level this plugin does not know is still surfaced, as a warning
    assert (logging.WARNING, "odd") in diagnostics
    assert not any("unknown Gradium message" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    ("ctor", "expected"),
    [({}, None), ({"log_level": "warning"}, "warning"), ({"log_level": "error"}, "error")],
)
async def test_setup_asks_for_server_logs_only_when_enabled(ctor, expected):
    from unittest.mock import AsyncMock

    from livekit.plugins.gradium import STT

    ws = AsyncMock()
    session = MagicMock()
    session.ws_connect = AsyncMock(return_value=ws)
    stream = STT(api_key="test-key", http_session=session, **ctor).stream()
    try:
        await stream._connect_ws()
    finally:
        await stream.aclose()

    setup_msg = json.loads(ws.send_str.call_args_list[0].args[0])
    assert setup_msg.get("log_level") == expected


async def _setup_json_config(*, stream_language: str | None = None, **ctor: Any) -> dict[str, Any]:
    """The json_config of the setup message a stream of `STT(**ctor)` sends on connect."""
    from unittest.mock import AsyncMock

    from livekit.plugins.gradium import STT

    ws = AsyncMock()
    session = MagicMock()
    session.ws_connect = AsyncMock(return_value=ws)
    stt = STT(api_key="test-key", http_session=session, **ctor)
    stream = stt.stream(language=stream_language) if stream_language else stt.stream()
    try:
        await stream._connect_ws()
    finally:
        await stream.aclose()

    json_config: dict[str, Any] = json.loads(ws.send_str.call_args_list[0].args[0])["json_config"]
    return json_config


async def test_extra_json_config_is_sent_as_the_json_config():
    """Every model option, documented or newer than the plugin, reaches the server as given,
    so a new server option needs no plugin release."""
    extra = {"language": "fr", "delay_in_frames": 12, "some_future_option": [1, 2]}
    assert await _setup_json_config(extra_json_config=extra) == extra


async def test_stream_language_overrides_the_extra_json_config_language():
    """`stream(language=...)`, the framework-wide way to pick a language per stream, wins
    over the STT's json_config without a warning: it is not deprecated."""
    json_config = await _setup_json_config(
        stream_language="de", extra_json_config={"language": "fr", "temp": 0.2}
    )
    assert json_config == {"language": "de", "temp": 0.2}


@pytest.mark.parametrize(("stream_language", "expected"), [(None, "fr"), ("de", "de")])
async def test_target_language_alone_sets_the_output_language(stream_language, expected):
    """On a translating model `language` and `target_language` both name the output language:
    with only `target_language` set, the setup must not ask for English through `language`,
    a per-stream language must override both, and the transcripts report the language the
    text comes out in."""
    from livekit.plugins.gradium import STT

    session = _FakeSession()
    stt = STT(
        api_key="test-key",
        http_session=session,
        model_name="stt-translate",
        extra_json_config={"target_language": "fr"},
    )
    stream = stt.stream(language=stream_language) if stream_language else stt.stream()
    collector = _EventCollector(stream)
    try:
        session.ws.incoming.put_nowait(_text("bonjour", 0.5))
        session.ws.incoming.put_nowait(_step(0.95))
        session.ws.incoming.put_nowait(FLUSHED)
        events = await collector.wait_for(5)
    finally:
        await stream.aclose()

    setup = session.ws.sent_of("setup")[0]["json_config"]
    assert setup == {"language": expected, "target_language": expected}
    final = next(ev for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT)
    assert final.alternatives[0].language == expected
    # the STT's own options are untouched by a stream's override
    assert stt._opts.json_config == {"target_language": "fr"}


@pytest.mark.parametrize(
    ("ctor", "expected", "warning"),
    [
        pytest.param(
            {"language": "de", "extra_json_config": {"target_language": "fr"}},
            "de",
            "overrides",
            id="parameter-over-target",
        ),
        pytest.param(
            {"extra_json_config": {"language": "de", "target_language": "fr"}},
            "de",
            "conflicting",
            id="conflict-within-extra",
        ),
        pytest.param(
            {"language": "de", "extra_json_config": {"target_language": "de"}},
            "de",
            None,
            id="parameter-agrees",
        ),
        pytest.param(
            {"extra_json_config": {"language": "fr", "target_language": "fr"}},
            "fr",
            None,
            id="extra-agrees",
        ),
    ],
)
async def test_language_and_target_language_never_disagree(caplog, ctor, expected, warning):
    """The two are aliases on a translating model: `language` wins for both keys, in the
    setup and in the transcripts, with a warning when `target_language` asked for another."""
    from livekit.plugins.gradium import STT

    session = _FakeSession()
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.gradium"):
        stt = STT(
            api_key="test-key",
            model_name="stt-translate",
            http_session=session,
            **ctor,
        )
    stream = stt.stream()
    collector = _EventCollector(stream)
    try:
        session.ws.incoming.put_nowait(_text("hallo", 0.5))
        session.ws.incoming.put_nowait(_step(0.95))
        session.ws.incoming.put_nowait(FLUSHED)
        events = await collector.wait_for(5)
    finally:
        await stream.aclose()

    setup = session.ws.sent_of("setup")[0]["json_config"]
    assert setup == {"language": expected, "target_language": expected}
    final = next(ev for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT)
    assert final.alternatives[0].language == expected

    conflicts = [
        r.message
        for r in caplog.records
        if getattr(r, "json_config_key", None) == "target_language"
    ]
    if warning is None:
        assert conflicts == []
    else:
        assert len(conflicts) == 1 and warning in conflicts[0]


def _warned(caplog: pytest.LogCaptureFixture, word: str, parameter: str) -> bool:
    """Whether a warning whose message contains `word` was logged about `parameter`."""
    return any(
        r.levelno == logging.WARNING
        and word in r.getMessage()
        and getattr(r, "parameter", None) == parameter
        for r in caplog.records
    )


_PRECEDENCE_CASES = [
    ({"temperature": 0.3}, {"temp": 0.7}, {"language": "en", "temp": 0.3}),
    (
        {"keywords": ["Acme"]},
        {"keywords": {"words": ["Other"], "boost": 3.0}},
        {"language": "en", "keywords": {"words": ["Acme"], "boost": 3.0}},
    ),
    (
        {"keyword_boost": 5.0},
        {"keywords": {"words": ["Acme"], "boost": 3.0}},
        {"language": "en", "keywords": {"words": ["Acme"], "boost": 5.0}},
    ),
]


@pytest.mark.parametrize(("param", "extra", "expected"), _PRECEDENCE_CASES)
async def test_deprecated_parameter_takes_precedence_over_extra_json_config(
    param, extra, expected, caplog
):
    """A deprecated parameter still works and wins over the key it maps to, so code that
    sets both keeps its old behavior; the conflict and the deprecation are both logged."""
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.gradium"):
        json_config = await _setup_json_config(extra_json_config=extra, **param)

    assert json_config == expected
    (name,) = param
    assert _warned(caplog, "deprecated", name)
    assert _warned(caplog, "overrides", name)


async def test_language_parameter_takes_precedence_without_a_deprecation(caplog):
    """`language` is common across STT providers, so it stays a regular parameter: it wins
    over the json_config key, and only the conflict is logged."""
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.gradium"):
        json_config = await _setup_json_config(language="de", extra_json_config={"language": "fr"})

    assert json_config == {"language": "de"}
    assert _warned(caplog, "overrides", "language")
    assert not _warned(caplog, "deprecated", "language")


async def test_agreeing_parameter_and_extra_json_config_log_no_conflict(caplog):
    """Setting the same value both ways, as during a migration, is not a conflict: only the
    deprecation of `temperature` is logged."""
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.gradium"):
        json_config = await _setup_json_config(
            language="fr", temperature=0.3, extra_json_config={"language": "fr", "temp": 0.3}
        )

    assert json_config == {"language": "fr", "temp": 0.3}
    assert _warned(caplog, "deprecated", "temperature")
    assert not _warned(caplog, "deprecated", "language")
    assert not _warned(caplog, "overrides", "language")
    assert not _warned(caplog, "overrides", "temperature")


async def test_setup_sends_only_the_language_by_default():
    """Without extra options, the setup leaves every other model option, such as the
    delay, to the server's defaults rather than to values hardcoded in the plugin."""
    assert await _setup_json_config() == {"language": "en"}


async def test_keyword_conflict_warning_does_not_log_the_keywords(caplog):
    """Keywords can hold customer names or proprietary terms: the conflict warning names the
    parameter and the key, never the lists, so they stay out of structured logs."""
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.gradium"):
        await _setup_json_config(
            keywords=["SecretCorp"], extra_json_config={"keywords": {"words": ["HiddenTerm"]}}
        )

    assert _warned(caplog, "overrides", "keywords")
    logged = " ".join(repr(vars(r)) for r in caplog.records)
    assert "SecretCorp" not in logged and "HiddenTerm" not in logged


def test_non_serializable_extra_json_config_is_rejected_at_construction():
    """A value json.dumps rejects, such as a set, fails where it was passed instead of on
    every stream's connect."""
    from livekit.plugins.gradium import STT

    with pytest.raises(ValueError, match="JSON serializable"):
        STT(api_key="test-key", extra_json_config={"keywords": {"words": {"Acme"}}})


@pytest.mark.parametrize(
    "ctor",
    [
        {"extra_json_config": {"temp": float("nan")}},
        {"extra_json_config": {"keywords": {"words": ["Acme"], "boost": float("inf")}}},
        {"temperature": float("nan")},
        {"keywords": ["Acme"], "keyword_boost": float("-inf")},
    ],
)
def test_non_finite_floats_are_rejected_at_construction(ctor):
    """json.dumps writes them as bare NaN and Infinity by default, which is invalid JSON."""
    from livekit.plugins.gradium import STT

    with pytest.raises(ValueError, match="JSON serializable"):
        STT(api_key="test-key", **ctor)


async def test_socket_is_closed_when_the_setup_send_fails():
    """The stream only closes a socket `_connect_ws` returns, so a failed setup send must
    close it there, or each retry leaks a connection."""
    from unittest.mock import AsyncMock

    from livekit.plugins.gradium import STT

    ws = AsyncMock()
    ws.send_str.side_effect = ConnectionResetError
    session = MagicMock()
    session.ws_connect = AsyncMock(return_value=ws)
    stream = STT(api_key="test-key", http_session=session).stream()
    try:
        with pytest.raises(ConnectionResetError):
            await stream._connect_ws()
    finally:
        await stream.aclose()

    ws.close.assert_awaited_once()


async def test_extra_json_config_is_copied_at_construction():
    """Mutating the caller's dict after construction does not change what later streams
    send: the options of an STT are fixed once it is built."""
    from livekit.plugins.gradium import STT

    words = ["Acme"]
    extra: dict[str, Any] = {"padding_bonus": 0.5, "keywords": {"words": words}}
    stt = STT(api_key="test-key", extra_json_config=extra)
    extra["padding_bonus"] = 9.0
    words.append("Other")
    assert stt._opts.json_config == {"padding_bonus": 0.5, "keywords": {"words": ["Acme"]}}


def test_stt_default_language():
    """STT defaults to English."""
    from livekit.plugins.gradium import STT

    stt = STT(api_key="test-key")

    assert stt._opts.language == "en"


async def test_processed_audio_is_reported_as_usage():
    """The audio the server processed is reported every few seconds and at the end."""
    listening = (0.01,) * len(VAD_HORIZONS)
    # steps up to 6.32 s of processed audio
    frames = [READY] + [_vad_step(i, listening) for i in range(80)]
    stt, _, _ = _make_stt(frames)

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.push_frame(_audio_frame())
    stream.end_input()
    try:
        events = await _collect_until(stream, lambda ev: False, timeout=5.0)
    finally:
        await stream.aclose()

    usage = [
        ev.recognition_usage.audio_duration
        for ev in events
        if ev.type == SpeechEventType.RECOGNITION_USAGE and ev.recognition_usage
    ]
    assert len(usage) == 2  # one at 5 s, the remainder when the session ends
    assert sum(usage) == pytest.approx(79 * 0.08)


def test_stt_custom_language():
    """STT accepts custom language."""
    from livekit.plugins.gradium import STT

    stt = STT(api_key="test-key", language="fr")

    assert stt._opts.language == "fr"


def test_stream_language_overrides_stream_options():
    """stream language overrides the copied stream config."""
    from livekit.plugins.gradium import STT

    stt = STT(api_key="test-key", language="fr", http_session=MagicMock())

    def _fake_create_task(coro, *args, **kwargs):
        coro.close()
        task = MagicMock()
        return task

    with patch("livekit.agents.stt.stt.asyncio.create_task", side_effect=_fake_create_task):
        stream = stt.stream(language="de")

    assert stream._opts.language == "de"
    assert stt._opts.language == "fr"


@pytest.mark.asyncio
async def test_speech_stream_sends_language_in_json_config():
    """SpeechStream sends language in setup json_config."""
    from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, LanguageCode
    from livekit.plugins.gradium import STT
    from livekit.plugins.gradium.stt import SpeechStream, STTOptions

    sent_messages: list[str] = []

    class FakeWebSocket:
        async def send_str(self, message: str) -> None:
            sent_messages.append(message)

    class FakeSession:
        async def ws_connect(self, url, headers, **kwargs):
            return FakeWebSocket()

    stt = STT(api_key="test-key")
    opts = STTOptions(language=LanguageCode("pt"), json_config={"temp": 0.3})

    def _fake_create_task(coro, *args, **kwargs):
        coro.close()
        task = MagicMock()
        return task

    with patch("livekit.agents.stt.stt.asyncio.create_task", side_effect=_fake_create_task):
        stream = SpeechStream(
            stt=stt,
            opts=opts,
            conn_options=DEFAULT_API_CONNECT_OPTIONS,
            api_key="test-key",
            model_endpoint="wss://api.gradium.ai/api/speech/asr",
            model_name="default",
            http_session=FakeSession(),
        )

    await stream._connect_ws()

    setup_msg = json.loads(sent_messages[0])
    assert setup_msg["json_config"] == {"language": "pt", "temp": 0.3}


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, None),
        ({"keywords": []}, None),
        ({"keywords": ["pare-chocs", "AccèsD"]}, {"words": ["pare-chocs", "AccèsD"]}),
        (
            {"keywords": ["pare-chocs"], "keyword_boost": 5.0},
            {"words": ["pare-chocs"], "boost": 5.0},
        ),
    ],
)
async def test_speech_stream_sends_keywords_in_json_config(options, expected):
    """Keywords and their boost are sent in setup json_config only when set."""
    from livekit.plugins.gradium import STT

    sent_messages: list[str] = []

    class FakeWebSocket:
        async def send_str(self, message: str) -> None:
            sent_messages.append(message)

    class FakeSession:
        async def ws_connect(self, url, headers, **kwargs):
            return FakeWebSocket()

    stt = STT(api_key="test-key", http_session=FakeSession(), **options)

    def _fake_create_task(coro, *args, **kwargs):
        coro.close()
        return MagicMock()

    with patch("livekit.agents.stt.stt.asyncio.create_task", side_effect=_fake_create_task):
        stream = stt.stream()

    await stream._connect_ws()

    json_config = json.loads(sent_messages[0])["json_config"]
    assert json_config.get("keywords") == expected


def test_keywords_are_copied_from_the_caller():
    """Editing the caller's list after construction does not change the sent keywords."""
    from livekit.plugins.gradium import STT

    terms = ["Acme"]
    stt = STT(api_key="test-key", keywords=terms)
    terms.clear()

    assert stt._opts.json_config["keywords"] == {"words": ["Acme"]}


class _FakeMessage:
    def __init__(self, payload: dict) -> None:
        import aiohttp

        self.type = aiohttp.WSMsgType.TEXT
        self.data = json.dumps(payload)


class _FakeWebSocket:
    def __init__(self) -> None:
        self.incoming: asyncio.Queue[dict] = asyncio.Queue()
        self.sent: list[dict] = []
        self.close_code = None

    async def send_str(self, message: str) -> None:
        self.sent.append(json.loads(message))

    def sent_of(self, type_: str) -> list[dict]:
        return [msg for msg in self.sent if msg["type"] == type_]

    async def wait_sent(self, type_: str, count: int = 1) -> list[dict]:
        for _ in range(500):
            if len(self.sent_of(type_)) >= count:
                return self.sent_of(type_)
            await asyncio.sleep(0.01)
        raise AssertionError(f"expected {count} {type_} messages, got {self.sent}")

    async def ping(self) -> None:
        pass

    async def receive(self) -> _FakeMessage:
        return _FakeMessage(await self.incoming.get())

    async def close(self) -> None:
        pass


class _FakeSession:
    def __init__(self) -> None:
        self.ws = _FakeWebSocket()

    async def ws_connect(self, url, headers, **kwargs) -> _FakeWebSocket:
        return self.ws


def _step(inactivity_prob: float, total_duration_s: float = 1.0) -> dict:
    return {
        "type": "step",
        "total_duration_s": total_duration_s,
        "vad": [
            {"horizon_s": horizon_s, "inactivity_prob": inactivity_prob}
            for horizon_s in (0.5, 1.0, 2.0)
        ],
    }


class _EventCollector:
    """Collects speech events from a stream in the background."""

    def __init__(self, stream) -> None:
        self.events: list = []
        self._task = asyncio.create_task(self._collect(stream))

    async def _collect(self, stream) -> None:
        from livekit.agents.stt import SpeechEventType

        async for ev in stream:
            if ev.type != SpeechEventType.RECOGNITION_USAGE:
                self.events.append(ev)

    async def wait_for(self, count: int) -> list:
        for _ in range(500):
            if len(self.events) >= count:
                return self.events
            await asyncio.sleep(0.01)
        raise AssertionError(f"expected {count} events, got {self.events}")

    async def drain(self, ws: _FakeWebSocket) -> None:
        while not ws.incoming.empty():
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_vad_start_of_speech_opens_a_turn_before_any_text():
    """With vad_start_threshold, VAD activity starts speech, ignoring warm-up steps."""
    from livekit.agents.stt import SpeechEventType
    from livekit.plugins.gradium import STT

    session = _FakeSession()
    stt = STT(api_key="test-key", http_session=session, vad_start_threshold=0.4)
    stream = stt.stream()
    collector = _EventCollector(stream)
    try:
        # warm-up steps sent before any audio was processed read as activity
        for prob in (0.1, 0.1):
            session.ws.incoming.put_nowait(_step(prob, total_duration_s=0.0))
        await collector.drain(session.ws)
        assert collector.events == []

        # speech right from the first processed audio opens the turn
        session.ws.incoming.put_nowait(_step(0.2, total_duration_s=0.08))
        events = await collector.wait_for(1)
        assert [ev.type for ev in events] == [SpeechEventType.START_OF_SPEECH]

        # text in the open turn does not start it again
        session.ws.incoming.put_nowait({"type": "text", "text": "hello", "start_s": 0.5})
        events = await collector.wait_for(2)
        assert [ev.type for ev in events] == [
            SpeechEventType.START_OF_SPEECH,
            SpeechEventType.INTERIM_TRANSCRIPT,
        ]
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_vad_start_of_speech_without_text_still_ends_the_turn():
    """A VAD-opened turn without text ends on inactivity and the next one can open."""
    from livekit.agents.stt import SpeechEventType
    from livekit.plugins.gradium import STT

    session = _FakeSession()
    stt = STT(api_key="test-key", http_session=session, vad_start_threshold=0.4)
    stream = stt.stream()
    collector = _EventCollector(stream)
    try:
        session.ws.incoming.put_nowait(_step(0.2))
        session.ws.incoming.put_nowait(_step(0.95))
        session.ws.incoming.put_nowait({"type": "flushed", "flush_id": 1})
        session.ws.incoming.put_nowait(_step(0.2))

        events = await collector.wait_for(4)
        assert [ev.type for ev in events] == [
            SpeechEventType.START_OF_SPEECH,
            SpeechEventType.FINAL_TRANSCRIPT,
            SpeechEventType.END_OF_SPEECH,
            SpeechEventType.START_OF_SPEECH,
        ]
        assert events[1].alternatives[0].text == ""
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_vad_start_of_speech_is_off_by_default():
    """Without vad_start_threshold, speech only starts on the first transcribed text."""
    from livekit.agents.stt import SpeechEventType
    from livekit.plugins.gradium import STT

    session = _FakeSession()
    stt = STT(api_key="test-key", http_session=session)
    stream = stt.stream()
    collector = _EventCollector(stream)
    try:
        for prob in (0.9, 0.2, 0.2):
            session.ws.incoming.put_nowait(_step(prob))
        await collector.drain(session.ws)
        assert collector.events == []

        session.ws.incoming.put_nowait({"type": "text", "text": "hello", "start_s": 0.5})
        events = await collector.wait_for(2)
        assert [ev.type for ev in events] == [
            SpeechEventType.START_OF_SPEECH,
            SpeechEventType.INTERIM_TRANSCRIPT,
        ]
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_vad_start_of_speech_with_vad_bucket_zero():
    """vad_bucket=0 selects the first horizon for both the start and the end of a turn."""
    from livekit.agents.stt import SpeechEventType
    from livekit.plugins.gradium import STT

    session = _FakeSession()
    stt = STT(api_key="test-key", http_session=session, vad_bucket=0, vad_start_threshold=0.4)
    stream = stt.stream()
    collector = _EventCollector(stream)
    try:

        def bucket_zero_step(inactivity_prob: float) -> dict:
            # the other buckets disagree, so only bucket 0 can drive the turn
            step = _step(1.0 - inactivity_prob)
            step["vad"][0]["inactivity_prob"] = inactivity_prob
            return step

        session.ws.incoming.put_nowait(bucket_zero_step(0.2))
        session.ws.incoming.put_nowait(bucket_zero_step(0.95))
        session.ws.incoming.put_nowait({"type": "flushed", "flush_id": 1})

        events = await collector.wait_for(3)
        assert [ev.type for ev in events] == [
            SpeechEventType.START_OF_SPEECH,
            SpeechEventType.FINAL_TRANSCRIPT,
            SpeechEventType.END_OF_SPEECH,
        ]
    finally:
        await stream.aclose()


def _final_texts(events: list) -> list[str]:
    return [ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT]


@contextlib.asynccontextmanager
async def _open_stream(**options: Any):
    """A stream on a `_FakeWebSocket`, with its events collected in the background."""
    from livekit.plugins.gradium import STT

    session = _FakeSession()
    stream = STT(api_key="test-key", http_session=session, **options).stream()
    try:
        yield session.ws, stream, _EventCollector(stream)
    finally:
        await stream.aclose()


async def test_vad_trip_flushes_once_and_only_its_reply_ends_the_turn():
    """The trip sends one flush and no audio, and the turn stays open until the `flushed`
    with that id: not when the VAD flickers, not after the model delay, not on another id.
    Ending it earlier would lose the words the model still holds."""
    async with _open_stream() as (ws, _, collector):
        ws.incoming.put_nowait(_text("hello", 0.5))
        # a trip, a flicker, then more steps than any model delay
        for prob in (0.95, 0.2, *(0.95,) * 20):
            ws.incoming.put_nowait(_step(prob))
        ws.incoming.put_nowait({"type": "flushed", "flush_id": 99})
        await collector.drain(ws)
        # nothing but the setup and one flush: no silence pushes the words out
        assert ws.sent[1:] == [{"type": "flush", "flush_id": 1}]
        assert _final_texts(collector.events) == []

        # the word the model held comes out before the reply
        ws.incoming.put_nowait(_text("world", 0.8))
        ws.incoming.put_nowait(FLUSHED)
        events = await collector.wait_for(6)
        assert [ev.type for ev in events] == [
            SpeechEventType.START_OF_SPEECH,
            SpeechEventType.INTERIM_TRANSCRIPT,
            SpeechEventType.PREFLIGHT_TRANSCRIPT,
            SpeechEventType.INTERIM_TRANSCRIPT,
            SpeechEventType.FINAL_TRANSCRIPT,
            SpeechEventType.END_OF_SPEECH,
        ]
        assert _final_texts(events) == ["hello world"]


async def _keep_alive(ws: _FakeWebSocket, seconds: int, inactivity_prob: float = 0.95) -> None:
    """Send one step per second, as a live server does and a silent socket would not."""
    for _ in range(seconds):
        ws.incoming.put_nowait(_step(inactivity_prob))
        await asyncio.sleep(1)


async def test_vad_flush_without_a_reply_ends_the_turn_at_the_connection_timeout(caplog):
    """A server that never answers the flush must not hold the turn open: the words the
    model already produced are finalized once the connection timeout runs out, and the
    next turn flushes again."""
    from livekit.agents import DEFAULT_API_CONNECT_OPTIONS

    timeout = DEFAULT_API_CONNECT_OPTIONS.timeout
    async with _open_stream() as (ws, _, collector):
        ws.incoming.put_nowait(_text("hello", 0.5))
        ws.incoming.put_nowait(_step(0.95))
        await ws.wait_sent("flush")

        await _keep_alive(ws, int(timeout) - 1)
        assert _final_texts(collector.events) == []
        await _keep_alive(ws, 2)
        assert _final_texts(collector.events) == ["hello"]
        assert "Gradium flush timed out, ending the turn" in caplog.text

        ws.incoming.put_nowait(_text("again", 5.0))
        ws.incoming.put_nowait(_step(0.95))
        assert [m["flush_id"] for m in await ws.wait_sent("flush", 2)] == [1, 2]


async def test_vad_confirm_steps_hold_the_turn_until_the_pause_is_confirmed():
    """With `vad_confirm_steps=2` the flush reply alone does not end the turn: the VAD must
    also stay tripped for two more steps, so the pause is not a flicker."""
    async with _open_stream(vad_confirm_steps=2) as (ws, _, collector):
        ws.incoming.put_nowait(_text("hello", 0.5))
        ws.incoming.put_nowait(_step(0.95))
        await ws.wait_sent("flush")
        ws.incoming.put_nowait(FLUSHED)
        ws.incoming.put_nowait(_step(0.95))
        await collector.drain(ws)
        assert _final_texts(collector.events) == []

        ws.incoming.put_nowait(_step(0.95))
        await collector.wait_for(5)
        assert _final_texts(collector.events) == ["hello"]


async def test_answered_flush_waits_for_the_confirmations_past_the_connection_timeout(caplog):
    """The connection timeout bounds the wait for the server's reply, not for the pause
    confirmation: once the flush is answered, only `vad_confirm_steps` ends the turn, even
    when dips keep the count short past the timeout."""
    from livekit.agents import DEFAULT_API_CONNECT_OPTIONS

    timeout = DEFAULT_API_CONNECT_OPTIONS.timeout
    async with _open_stream(vad_confirm_steps=3) as (ws, _, collector):
        ws.incoming.put_nowait(_text("hello", 0.5))
        ws.incoming.put_nowait(_step(0.95))
        await ws.wait_sent("flush")
        ws.incoming.put_nowait(FLUSHED)
        ws.incoming.put_nowait(_step(0.95))
        ws.incoming.put_nowait(_step(0.95))
        await _keep_alive(ws, int(timeout) + 2, inactivity_prob=0.85)
        assert _final_texts(collector.events) == []
        assert "Gradium flush timed out, ending the turn" not in caplog.text

        ws.incoming.put_nowait(_step(0.95))
        await collector.drain(ws)
        assert _final_texts(collector.events) == ["hello"]


async def test_vad_flicker_after_the_flush_keeps_the_turn_open_and_flushes_again():
    """The user resumes after the first flush was answered: the turn must not end there, the
    words that follow join the same turn, and the next pause flushes again to recover the
    words the model holds by then. Ending the turn would split the sentence in two."""
    async with _open_stream(vad_confirm_steps=2) as (ws, _, collector):
        ws.incoming.put_nowait(_text("hello", 0.5))
        ws.incoming.put_nowait(_step(0.95))
        await ws.wait_sent("flush")
        ws.incoming.put_nowait(FLUSHED)
        ws.incoming.put_nowait(_step(0.2))  # the user keeps talking
        ws.incoming.put_nowait(_text("world", 1.5))
        await collector.drain(ws)
        assert _final_texts(collector.events) == []

        ws.incoming.put_nowait(_step(0.95))
        assert [m["flush_id"] for m in await ws.wait_sent("flush", 2)] == [1, 2]
        ws.incoming.put_nowait({"type": "flushed", "flush_id": 2})
        ws.incoming.put_nowait(_step(0.95))
        ws.incoming.put_nowait(_step(0.95))
        events = await collector.wait_for(7)
        assert _final_texts(events) == ["hello world"]
        assert _preflights(events) == ["hello", "hello world"]


async def test_vad_hovering_without_new_words_still_ends_the_turn():
    """After the user stops, the VAD can hover around the threshold for seconds. Dips with no
    new words must not restart the count, or the turn stays open until the input ends: every
    step above the threshold since the last word counts, and one flush is enough. A word the
    flush recovers before its reply is not new speech either."""
    async with _open_stream(vad_confirm_steps=2) as (ws, _, collector):
        ws.incoming.put_nowait(_text("hello", 0.5))
        ws.incoming.put_nowait(_step(0.95))
        await ws.wait_sent("flush")
        ws.incoming.put_nowait(_text("world", 0.8))
        ws.incoming.put_nowait(FLUSHED)
        for prob in (0.85, 0.95, 0.85):
            ws.incoming.put_nowait(_step(prob))
        await collector.drain(ws)
        assert _final_texts(collector.events) == []

        ws.incoming.put_nowait(_step(0.95))
        await collector.wait_for(6)
        assert _final_texts(collector.events) == ["hello world"]
        assert ws.sent_of("flush") == [{"type": "flush", "flush_id": 1}]


def test_negative_vad_confirm_steps_is_rejected():
    from livekit.plugins.gradium import STT

    with pytest.raises(ValueError, match="vad_confirm_steps"):
        STT(api_key="test-key", vad_confirm_steps=-1)


async def test_vad_flush_sends_the_buffered_partial_frame_first():
    """The audio the caller pushed reaches the server before the flush that covers it. A
    partial frame held back would be missing from the words the flush recovers."""
    async with _open_stream() as (ws, stream, _):
        stream.push_frame(_audio_frame(0.04))  # half of the 80 ms frame size
        ws.incoming.put_nowait(_text("hello", 0.5))
        ws.incoming.put_nowait(_step(0.95))
        await ws.wait_sent("flush")
        assert [msg["type"] for msg in ws.sent[1:]] == ["audio", "flush"]


async def test_caller_flush_during_a_vad_flush_gets_the_whole_turn():
    """A commit while a trip's flush is in flight: the commit takes the first final it sees,
    so the trip's reply must not publish one. The words spoken between the two flushes
    arrive after that reply, and only the caller's reply carries the whole turn."""
    async with _open_stream() as (ws, stream, collector):
        ws.incoming.put_nowait(_text("book", 0.3))
        ws.incoming.put_nowait(_text("a", 0.5))
        ws.incoming.put_nowait(_step(0.95))
        await ws.wait_sent("flush")
        stream.flush()
        assert await ws.wait_sent("flush", 2) == [
            {"type": "flush", "flush_id": 1},
            {"type": "flush", "flush_id": 2},
        ]

        ws.incoming.put_nowait({"type": "flushed", "flush_id": 1})
        ws.incoming.put_nowait(_text("flight", 0.9))
        await collector.drain(ws)
        assert _final_texts(collector.events) == []

        ws.incoming.put_nowait({"type": "flushed", "flush_id": 2})
        await collector.drain(ws)
        assert _final_texts(collector.events) == ["book a flight"]
        assert [ev.type for ev in collector.events].count(SpeechEventType.END_OF_SPEECH) == 1


async def test_caller_flush_without_a_reply_does_not_hold_back_later_turns(caplog):
    """A commit the server never answers can only cost its own turn, which ends at the
    connection timeout. The next turn ends as soon as its own flush is answered: a stale
    commit left in flight must not make every later turn on the connection wait out the
    timeout."""
    from livekit.agents import DEFAULT_API_CONNECT_OPTIONS

    timeout = DEFAULT_API_CONNECT_OPTIONS.timeout
    async with _open_stream() as (ws, stream, collector):
        ws.incoming.put_nowait(_text("hello", 0.5))
        ws.incoming.put_nowait(_step(0.95))
        await ws.wait_sent("flush")
        stream.flush()
        await ws.wait_sent("flush", 2)
        # the trip's reply leaves the turn to the commit, whose reply never comes
        ws.incoming.put_nowait({"type": "flushed", "flush_id": 1})
        await _keep_alive(ws, int(timeout) + 1)
        assert _final_texts(collector.events) == ["hello"]
        assert "Gradium flush timed out, ending the turn" in caplog.text

        ws.incoming.put_nowait(_text("again", 15.0))
        ws.incoming.put_nowait(_step(0.95))
        assert [m["flush_id"] for m in await ws.wait_sent("flush", 3)] == [1, 2, 3]
        ws.incoming.put_nowait({"type": "flushed", "flush_id": 3})
        await collector.drain(ws)
        assert _final_texts(collector.events) == ["hello", "again"]


async def _commit_while_confirming(ws: _FakeWebSocket, stream: Any, collector: Any) -> None:
    """With `vad_confirm_steps=1`: the trip's flush is answered, the caller commits, and the
    step that confirms the pause arrives while the commit's flush is still unanswered."""
    ws.incoming.put_nowait(_text("book", 0.3))
    ws.incoming.put_nowait(_step(0.95))
    await ws.wait_sent("flush")
    ws.incoming.put_nowait(FLUSHED)
    await collector.drain(ws)
    stream.flush()
    await ws.wait_sent("flush", 2)
    ws.incoming.put_nowait(_step(0.95))
    await collector.drain(ws)


async def test_commit_during_the_pause_confirmation_gets_the_whole_turn():
    """A commit after the trip's flush was answered, but before `vad_confirm_steps` confirmed
    the pause: the commit takes the first final it sees, so the confirmation must not publish
    one without the words only the commit's flush recovers."""
    async with _open_stream(vad_confirm_steps=1) as (ws, stream, collector):
        await _commit_while_confirming(ws, stream, collector)
        assert _final_texts(collector.events) == []

        ws.incoming.put_nowait(_text("a flight", 0.9))
        ws.incoming.put_nowait({"type": "flushed", "flush_id": 2})
        await collector.drain(ws)
        assert _final_texts(collector.events) == ["book a flight"]


async def test_commit_during_the_pause_confirmation_without_a_reply_ends_at_the_timeout(caplog):
    """The confirmed pause leaves the turn to the commit, so a commit whose reply never comes
    must not hold the turn open: it ends at the connection timeout."""
    from livekit.agents import DEFAULT_API_CONNECT_OPTIONS

    timeout = DEFAULT_API_CONNECT_OPTIONS.timeout
    async with _open_stream(vad_confirm_steps=1) as (ws, stream, collector):
        await _commit_while_confirming(ws, stream, collector)
        await _keep_alive(ws, int(timeout) - 1)
        assert _final_texts(collector.events) == []
        await _keep_alive(ws, 2)
        assert _final_texts(collector.events) == ["book"]
        assert "Gradium flush timed out, ending the turn" in caplog.text


async def test_caller_flush_still_queued_holds_back_the_vad_flush_final():
    """The commit can sit behind audio still being sent when the trip's reply comes back:
    the caller's flush is not on the wire yet, but the trip's reply must already leave the
    turn to it."""
    async with _open_stream() as (ws, stream, collector):
        ws.incoming.put_nowait(_text("book", 0.3))
        ws.incoming.put_nowait(_step(0.95))
        await ws.wait_sent("flush")

        # stall the send loop on the audio ahead of the commit
        gate = asyncio.Event()
        send_str = ws.send_str

        async def gated_send_str(message: str) -> None:
            await gate.wait()
            await send_str(message)

        ws.send_str = gated_send_str
        stream.push_frame(_audio_frame())
        stream.flush()

        ws.incoming.put_nowait({"type": "flushed", "flush_id": 1})
        await collector.drain(ws)
        assert _final_texts(collector.events) == []

        gate.set()
        await ws.wait_sent("flush", 2)
        ws.incoming.put_nowait(_text("flight", 0.9))
        ws.incoming.put_nowait({"type": "flushed", "flush_id": 2})
        await collector.drain(ws)
        assert _final_texts(collector.events) == ["book flight"]


async def test_vad_trip_after_the_input_ended_is_left_to_end_of_stream(caplog):
    """A trip racing the end of input cannot queue a flush: the input channel is closed, and
    trying would log an error at the end of every such session. The server's `end_of_stream`
    ends the turn. The one flush sent is the one `end_input` asks for."""
    async with _open_stream() as (ws, stream, collector):
        stream.end_input()
        await ws.wait_sent("end_of_stream")
        ws.incoming.put_nowait(_text("hello", 0.5))
        ws.incoming.put_nowait(_step(0.95))
        ws.incoming.put_nowait(EOS)
        events = await collector.wait_for(4)
        assert _final_texts(events) == ["hello"]
        assert ws.sent[1:] == [{"type": "flush", "flush_id": 1}, EOS]
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR"] == []


async def test_flush_send_on_a_closed_socket_raises_the_retryable_close_error():
    """A flush racing the server's close reports the close, which the base class retries,
    not a raw send error."""
    frames = [READY, _text("hello", 0.1), _vad_step(1, SILENT)]
    stt, _, _ = _make_stt(frames, after_eos=["close"], fail_send_on="flush")

    stream = stt.stream(conn_options=CONN_OPTS)
    try:
        with pytest.raises(APIStatusError, match="closed unexpectedly") as excinfo:
            await _collect_until(stream, lambda ev: False)
        assert excinfo.value.retryable is True
    finally:
        await stream.aclose()


@pytest.mark.no_concurrent
async def test_internal_reconnect_reanchors_audio_clock(monkeypatch):
    from livekit.agents import APIConnectOptions
    from livekit.plugins.gradium.stt import STT

    from .stt_reconnect import ReconnectClock

    clock = ReconnectClock(monkeypatch)
    provider = STT(api_key="test-key", http_session=clock)
    stream = provider.stream(conn_options=APIConnectOptions(max_retry=0))
    try:
        await clock.check(stream, lambda: stream.update_options(buffer_size_seconds=0.1))
    finally:
        await stream.aclose()
        await provider.aclose()


async def test_end_input_sends_eos_and_finalizes_pending_text():
    """Closing the input sends end_of_stream; the server's EOS flushes the last words."""
    stt, _, ws = _make_stt([READY, _text("hello", 0.1), _text("world", 0.4)])

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.push_frame(_audio_frame())
    stream.end_input()
    try:
        events = await _collect_until(stream, lambda ev: False, timeout=5.0)
    finally:
        await stream.aclose()

    assert ws.sent[0]["type"] == "setup"
    assert ws.sent[-1] == {"type": "end_of_stream"}
    finals = [ev for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert [ev.alternatives[0].text for ev in finals] == ["hello world"]
    assert events[-1].type == SpeechEventType.END_OF_SPEECH


@pytest.mark.parametrize(("code", "retryable"), [(1011, True), (1003, False)])
async def test_error_frame_raises_api_error(code: int, retryable: bool):
    """The server's message is surfaced; a client error (1003) is not retried."""
    error = {"type": "error", "message": "Unsupported language 'xx'.", "code": code}
    stt, _, _ = _make_stt([READY, error, "close"])

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.push_frame(_audio_frame())
    try:
        with pytest.raises(APIStatusError, match="Unsupported language") as excinfo:
            await _collect_until(stream, lambda ev: False)
        assert excinfo.value.status_code == code
        assert excinfo.value.retryable is retryable
    finally:
        await stream.aclose()


async def test_non_object_frame_is_skipped():
    """Valid JSON that is not an object is logged and skipped, not fatal."""
    stt, _, _ = _make_stt([READY, ["unexpected"], _text("hello", 0.1)])

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.push_frame(_audio_frame())
    stream.end_input()
    try:
        events = await _collect_until(stream, lambda ev: False, timeout=5.0)
    finally:
        await stream.aclose()

    finals = [ev for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert [ev.alternatives[0].text for ev in finals] == ["hello"]


async def test_pending_text_is_finalized_when_the_server_closes_instead_of_replying():
    """A close in place of the server's end_of_stream must not lose the buffered words."""
    stt, _, _ = _make_stt([READY, _text("hello", 0.1), _text("world", 0.4)], after_eos=["close"])

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.push_frame(_audio_frame())
    stream.end_input()
    try:
        events = await _collect_until(stream, lambda ev: False, timeout=5.0)
    finally:
        await stream.aclose()

    finals = [ev for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT]
    assert [ev.alternatives[0].text for ev in finals] == ["hello world"]


async def test_error_frame_keeps_the_words_already_transcribed():
    """An error frame after end_input() still delivers the buffered words."""
    error = {"type": "error", "message": "Worker failure", "code": 1011}
    stt, _, _ = _make_stt([READY, _text("hello", 0.1)], after_eos=[error, "close"])

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.push_frame(_audio_frame())
    stream.end_input()
    events: list[Any] = []
    try:
        with pytest.raises(APIStatusError, match="Worker failure"):
            async for ev in stream:
                events.append(ev)
    finally:
        await stream.aclose()

    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["hello"]


async def test_server_ending_the_session_mid_input_finalizes_then_reconnects():
    """The server's end_of_stream while audio still flows: keep the words, and raise so
    the base class reconnects rather than the next audio write failing raw."""
    stt, _, _ = _make_stt([READY, _text("hello", 0.1), EOS, "close"])

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.push_frame(_audio_frame())
    try:
        with pytest.raises(APIStatusError, match="while input was still open") as excinfo:
            await _collect_until(stream, lambda ev: False)
        assert excinfo.value.retryable is True
    finally:
        await stream.aclose()


async def test_audio_send_on_a_closed_socket_raises_the_retryable_close_error():
    """An audio write racing the server's close reports the close, not a raw send error."""
    stt, _, _ = _make_stt([READY], after_eos=["close"], fail_send_on="audio")

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.push_frame(_audio_frame())
    try:
        with pytest.raises(APIStatusError, match="closed unexpectedly") as excinfo:
            await _collect_until(stream, lambda ev: False)
        assert excinfo.value.retryable is True
    finally:
        await stream.aclose()


async def test_final_end_of_stream_send_on_a_closed_socket_is_not_an_error():
    stt, _, _ = _make_stt(
        [READY, _text("hello", 0.1)], after_eos=["close"], fail_send_on="end_of_stream"
    )

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.push_frame(_audio_frame())
    stream.end_input()
    try:
        events = await _collect_until(stream, lambda ev: False, timeout=5.0)  # no exception
    finally:
        await stream.aclose()
    finals = [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.FINAL_TRANSCRIPT
    ]
    assert finals == ["hello"]


async def test_preflight_transcript_is_emitted_when_the_vad_first_trips():
    """The first positive VAD step sends the words so far as a preflight transcript, so the
    session can start generating while the flush recovers the words the model still holds."""
    frames = [READY, _text("hello", 0.1), _text("world", 0.4), _vad_step(0, SILENT), FLUSHED]
    stt, _, _ = _make_stt(frames)

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.push_frame(_audio_frame())
    try:
        events = await _collect_until(
            stream, lambda ev: ev.type == SpeechEventType.FINAL_TRANSCRIPT
        )
    finally:
        await stream.aclose()

    types = [ev.type for ev in events]
    assert types == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
        SpeechEventType.INTERIM_TRANSCRIPT,
        SpeechEventType.PREFLIGHT_TRANSCRIPT,
        SpeechEventType.FINAL_TRANSCRIPT,
    ]
    assert events[3].alternatives[0].text == "hello world"
    assert events[4].alternatives[0].text == "hello world"


def _preflights(events: list[Any]) -> list[str]:
    return [
        ev.alternatives[0].text for ev in events if ev.type == SpeechEventType.PREFLIGHT_TRANSCRIPT
    ]


async def test_preflight_transcript_carries_the_end_text_timing():
    """When the server already sent `end_text` at the trip, the preview reports the same
    end_time as the final transcript of the turn."""
    frames = [READY, _text("hello", 0.1), {"type": "end_text", "stop_s": 0.4}]
    frames += [_vad_step(0, SILENT), FLUSHED]
    stt, _, _ = _make_stt(frames)

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.start_time_offset = 7.0
    # the boundary lies within audio already sent, as a real `end_text` always does
    stream.push_frame(_audio_frame(1.0))
    try:
        events = await _collect_until(
            stream, lambda ev: ev.type == SpeechEventType.FINAL_TRANSCRIPT
        )
    finally:
        await stream.aclose()

    preflight = next(ev for ev in events if ev.type == SpeechEventType.PREFLIGHT_TRANSCRIPT)
    final = events[-1]
    # the offset is anchored at the first frame's capture time: its push minus its duration
    assert final.alternatives[0].end_time == pytest.approx(7.0 - 1.0 + 0.4, abs=0.01)
    assert preflight.alternatives[0].end_time == pytest.approx(final.alternatives[0].end_time)


async def test_preflight_transcript_has_no_end_time_before_end_text():
    """Words still being transcribed at the trip have no end timing yet."""
    frames = [READY, _text("hello", 0.1), _vad_step(0, SILENT)]
    stt, _, _ = _make_stt(frames)

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.start_time_offset = 7.0
    stream.push_frame(_audio_frame())
    try:
        events = await _collect_until(
            stream, lambda ev: ev.type == SpeechEventType.PREFLIGHT_TRANSCRIPT
        )
    finally:
        await stream.aclose()

    assert events[-1].alternatives[0].end_time == 0.0


async def test_no_preflight_transcript_without_words():
    """A VAD-only turn (vad_start_threshold) has nothing to preview."""
    frames = [READY, _vad_step(1, (0.1,) * len(VAD_HORIZONS)), _vad_step(2, SILENT), FLUSHED]
    stt, _, _ = _make_stt(frames, vad_start_threshold=0.5)

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.push_frame(_audio_frame())
    try:
        events = await _collect_until(stream, lambda ev: ev.type == SpeechEventType.END_OF_SPEECH)
    finally:
        await stream.aclose()

    assert _preflights(events) == []


async def test_preflight_transcript_can_be_disabled():
    """`preflight_trigger=None` keeps the interim and final events but previews nothing."""
    frames = [READY, _text("hello", 0.1), _vad_step(0, SILENT), FLUSHED]
    stt, _, _ = _make_stt(frames, preflight_trigger=None)

    stream = stt.stream(conn_options=CONN_OPTS)
    stream.push_frame(_audio_frame())
    try:
        events = await _collect_until(
            stream, lambda ev: ev.type == SpeechEventType.FINAL_TRANSCRIPT
        )
    finally:
        await stream.aclose()

    assert _preflights(events) == []
    assert [ev.type for ev in events] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
        SpeechEventType.FINAL_TRANSCRIPT,
    ]


def test_unknown_preflight_trigger_is_rejected():
    """A misspelt trigger raises instead of silently disabling the preview."""
    with pytest.raises(ValueError, match="preflight_trigger"):
        _make_stt([READY], preflight_trigger="VAD_TRIP")


@pytest.mark.asyncio
async def test_manual_flush_asks_the_server_and_finalizes_on_its_reply():
    """A flush (`commit_user_turn`) asks the server for the words the model delay still holds
    and finalizes on its `flushed` reply, so they make it into the final transcript instead
    of the next turn."""
    from livekit.agents.stt import SpeechEventType
    from livekit.plugins.gradium import STT

    session = _FakeSession()
    stt = STT(api_key="test-key", http_session=session)
    assert stt.capabilities.manual_flush
    stream = stt.stream()
    collector = _EventCollector(stream)
    try:
        session.ws.incoming.put_nowait(READY)
        session.ws.incoming.put_nowait(_text("hello", 0.1))
        await collector.wait_for(2)

        stream.flush()
        await collector.drain(session.ws)
        assert session.ws.sent[-1] == {"type": "flush", "flush_id": 1}

        # the held word comes out before the server confirms the flush
        session.ws.incoming.put_nowait(_text("world", 0.4))
        session.ws.incoming.put_nowait({"type": "flushed", "flush_id": 1})
        events = await collector.wait_for(5)
        assert [ev.type for ev in events] == [
            SpeechEventType.START_OF_SPEECH,
            SpeechEventType.INTERIM_TRANSCRIPT,
            SpeechEventType.INTERIM_TRANSCRIPT,
            SpeechEventType.FINAL_TRANSCRIPT,
            SpeechEventType.END_OF_SPEECH,
        ]
        assert events[3].alternatives[0].text == "hello world"
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_manual_flush_without_speech_answers_with_an_empty_final():
    """A commit while nothing was heard must not wait for its transcript timeout."""
    from livekit.agents.stt import SpeechEventType
    from livekit.plugins.gradium import STT

    session = _FakeSession()
    stt = STT(api_key="test-key", http_session=session)
    stream = stt.stream()
    collector = _EventCollector(stream)
    try:
        session.ws.incoming.put_nowait(READY)
        await collector.drain(session.ws)

        stream.flush()
        session.ws.incoming.put_nowait({"type": "flushed", "flush_id": 1})
        events = await collector.wait_for(1)
        assert [ev.type for ev in events] == [SpeechEventType.FINAL_TRANSCRIPT]
        assert events[0].alternatives[0].text == ""
    finally:
        await stream.aclose()
