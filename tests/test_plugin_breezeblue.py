from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import pytest

from livekit.agents import APIConnectionError, APIStatusError, APITimeoutError, tts, utils
from livekit.agents.types import APIConnectOptions
from livekit.plugins import breezeblue

pytestmark = pytest.mark.unit
_PCM = b"\x00\x08" * 1920
_NO_RETRY = APIConnectOptions(max_retry=0)


class _Socket:
    def __init__(self, **limits):
        self.frames = asyncio.Queue()
        self.sent = []
        self.turn = None
        self.closed = False
        self.on_append = self.audio
        self.push("session.ready", **limits)

    def push(self, kind, **fields):
        data = {"type": kind, **fields}
        if self.turn:
            data.setdefault("turn_id", self.turn)
        self.frames.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, json.dumps(data), ""))

    def pcm(self, data):
        self.frames.put_nowait(aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, data, ""))

    def audio(self):
        self.push("audio.started")
        self.pcm(_PCM)

    async def receive(self):
        return await self.frames.get()

    async def send_json(self, data):
        self.sent.append(data)
        kind = data["type"]
        if kind == "turn.start":
            assert self.turn is None
            self.turn = data["turn_id"]
            self.push("turn.started")
        elif kind == "session.update":
            assert self.turn is None and data["instructions"]
            self.push("session.updated")
        elif kind == "ping":
            self.push("pong")
        else:
            assert data["turn_id"] == self.turn
            if kind == "text.append":
                self.on_append()
            elif kind == "turn.end":
                self.push("turn.done")
                self.push("usage.committed")
                self.turn = None
            elif kind == "turn.cancel":
                self.turn = None
            else:
                pytest.fail(f"Unexpected message {kind}")

    async def close(self):
        self.closed = True

    def messages(self, kind):
        return [msg for msg in self.sent if msg["type"] == kind]


def _http(*sockets):
    return Mock(ws_connect=AsyncMock(side_effect=sockets), close=AsyncMock())


def _tts(http, **kwargs):
    return breezeblue.TTS(voice="voice/id", api_key="test", http_session=http, **kwargs)


async def _collect(provider, text="Hello.", options=_NO_RETRY):
    async with provider.synthesize(text, conn_options=options) as stream:
        return b"".join([ev.frame.data.tobytes() async for ev in stream])


async def test_incremental_text_generates_before_flush_and_preserves_deltas():
    ws = _Socket()
    http = _http(ws)
    metrics = []
    async with _tts(http) as provider:
        assert provider.capabilities.streaming
        provider.on("metrics_collected", metrics.append)
        async with provider.stream(conn_options=_NO_RETRY) as stream:
            stream.push_text("Hello")
            assert (await anext(stream)).frame.sample_rate == 24000
            assert not ws.messages("turn.end")
            stream.push_text(" ")
            stream.push_text("world!")
            stream.end_input()
            assert [ev async for ev in stream]
        assert provider.model == "breeze-tts-2.6"
        assert len(metrics) == 1
        assert len(ws.messages("turn.start")) == len(ws.messages("turn.end")) == 1
        assert [x["text"] for x in ws.messages("text.append")] == ["Hello", " ", "world!"]
    url = http.ws_connect.call_args.args[0]
    opts = http.ws_connect.call_args.kwargs
    assert url.endswith("/v1/text-to-speech/voice%2Fid/stream-input-bidi")
    assert opts["headers"]["xi-api-key"] == "test"
    assert opts["params"] == {"model_id": "breeze-tts-2.6", "enable_logging": "false"}
    assert not ws.messages("session.update")
    assert ws.closed
    http.close.assert_not_called()


async def test_one_shot_and_stream_share_connection_without_duplicate_metrics():
    ws = _Socket()
    http = _http(ws)
    metrics = []
    with patch.object(utils.http_context, "http_session", return_value=http):
        async with _tts(None) as provider:
            provider.on("metrics_collected", metrics.append)
            assert await _collect(provider) == _PCM
            async with provider.stream() as stream:
                stream.push_text("The next reply.")
                stream.flush()
                assert (await anext(stream)).frame.num_channels == 1
                stream.end_input()
                assert [ev async for ev in stream]
    http.ws_connect.assert_awaited_once()
    assert len({m["turn_id"] for m in ws.messages("turn.start")}) == 2
    assert len(ws.messages("turn.end")) == 2
    assert [m.streamed for m in metrics] == [False, True]
    http.close.assert_not_called()


async def test_instructions_apply_between_turns_and_clear_on_fresh_connection():
    first, second, third = _Socket(), _Socket(), _Socket()
    http = _http(first, second, third)
    settings = breezeblue.VoiceSettings(speed=1.1, volume=0.8)
    async with _tts(
        http, instructions="Softly.", language="en-US", voice_settings=settings
    ) as provider:
        await _collect(provider)
        provider.update_options(instructions="Clearly.")
        await _collect(provider)
        provider.update_options(instructions="")
        await _collect(provider)
        provider.update_options(voice="different")
        await _collect(provider)
    assert [e["instructions"] for e in first.messages("session.update")] == ["Softly.", "Clearly."]
    assert not second.messages("session.update")
    assert http.ws_connect.await_count == 3
    assert http.ws_connect.call_args.args[0].endswith("/different/stream-input-bidi")
    assert http.ws_connect.call_args.kwargs["params"] == {
        "model_id": "breeze-tts-2.6",
        "enable_logging": "false",
        "speed": "1.1",
        "volume": "0.8",
        "language_code": "en",
    }


async def test_voice_change_during_handshake_discards_stale_socket():
    first, second = _Socket(), _Socket()
    http = _http(first, second)
    async with _tts(http) as provider:

        async def ready_after_voice_change():
            provider.update_options(voice="new")
            return await first.frames.get()

        first.receive = ready_after_voice_change
        assert await _collect(provider)
        assert await _collect(provider)
    assert first.closed and not first.sent
    assert http.ws_connect.await_count == 2
    assert http.ws_connect.call_args.args[0].endswith("/new/stream-input-bidi")
    assert len(second.messages("turn.start")) == 2


@pytest.mark.virtual_time
@pytest.mark.parametrize("phase", ["session.update", "turn.start", "audio"])
async def test_cancel_and_reuse_ignores_late_turn_events(phase):
    ws = _Socket()
    http = _http(ws)
    async with _tts(http) as provider:
        async with provider.stream() as stream:
            stream.push_text("First")
            await anext(stream)
            loop = asyncio.get_running_loop()
            started = loop.time()
        assert len(ws.messages("turn.cancel")) == 1
        previous = ws.messages("turn.start")[0]["turn_id"]

        if phase == "session.update":
            provider.update_options(instructions="Clearly.")
        if phase != "audio":
            ws.push("error", turn_id=previous, code="VALIDATION_ERROR")

        def next_audio():
            if phase == "audio":
                ws.push("error", turn_id=previous, code="VALIDATION_ERROR")
            ws.push("turn.cancelled", turn_id=previous)
            ws.push("audio.started", turn_id=previous)
            ws.pcm(b"\xff" * 1920)
            ws.audio()

        ws.on_append = next_audio
        assert await _collect(provider) == _PCM
        assert loop.time() == started
    http.ws_connect.assert_awaited_once()


@pytest.mark.parametrize("tagged", [False, True])
async def test_admission_propagates_session_and_current_turn_errors(tagged):
    ws = _Socket()
    send = ws.send_json

    async def reject(data):
        if data["type"] == "turn.start":
            fields = {"turn_id": data["turn_id"]} if tagged else {}
            ws.push("error", code="VALIDATION_ERROR", **fields)
        await send(data)

    ws.send_json = reject
    async with _tts(_http(ws)) as provider:
        with pytest.raises(APIStatusError, match="VALIDATION_ERROR"):
            await _collect(provider)
    assert not ws.messages("text.append")


async def test_session_expiring_before_turn_started_retires_socket_after_current_turn():
    first, second = _Socket(), _Socket()
    first.push("session.expiring")
    async with _tts(_http(first, second)) as provider:
        assert await _collect(provider) == _PCM
        assert await _collect(provider) == _PCM
    assert len(first.messages("turn.start")) == len(second.messages("turn.start")) == 1


async def test_concurrent_streams_get_separate_connections():
    primary, other = _Socket(), _Socket()
    async with _tts(_http(primary, other)) as provider:
        async with provider.stream() as stream:
            stream.push_text("First")
            await anext(stream)
            assert await _collect(provider) == _PCM
            stream.end_input()
            assert [ev async for ev in stream]
    assert all(len(ws.messages("turn.end")) == 1 for ws in (primary, other))


@pytest.mark.parametrize("text", ["€" * 683 + " ", "a" * 2000 + "last"])
async def test_server_limits_preserve_input_and_one_livekit_segment(text):
    ws = _Socket()
    async with _tts(_http(ws)) as provider, provider.stream(conn_options=_NO_RETRY) as stream:
        stream.push_text(text)
        stream.end_input()
        events = [ev async for ev in stream]
    assert sum(ev.is_final for ev in events) == 1
    appends = ws.messages("text.append")
    assert "".join(msg["text"] for msg in appends) == text
    assert all(len(msg["text"].encode()) <= 2048 for msg in appends)
    assert (
        len(ws.messages("turn.start")) == len(ws.messages("turn.end")) == (len(text) + 1999) // 2000
    )


async def test_shorter_advertised_limits_apply_across_deltas():
    ws = _Socket(max_turn_characters=5, max_append_bytes=4)
    async with _tts(_http(ws)) as provider, provider.stream(conn_options=_NO_RETRY) as stream:
        for chunk in ("abc", "de", "fg€!"):
            stream.push_text(chunk)
        stream.end_input()
        assert [e async for e in stream]
    assert [e["text"] for e in ws.messages("text.append")] == ["abc", "de", "fg", "€!"]
    assert len(ws.messages("turn.end")) == 2


@pytest.mark.parametrize(
    ("deltas", "expected"),
    [
        (["An inter", "rup", "tion."], ["An ", "interruption."]),
        (["One.abcdefghijk"], ["One.", "abcdefghijk"]),
        (["An inter", "est"], ["An interest"]),
    ],
)
async def test_rollover_keeps_words_together_across_deltas(deltas, expected):
    ws = _Socket(max_turn_characters=14, max_append_bytes=4)
    async with _tts(_http(ws)) as provider, provider.stream(conn_options=_NO_RETRY) as stream:
        for delta in deltas:
            stream.push_text(delta)
        stream.end_input()
        events = [ev async for ev in stream]
    assert sum(ev.is_final for ev in events) == 1
    assert [
        "".join(m["text"] for m in ws.messages("text.append") if m["turn_id"] == start["turn_id"])
        for start in ws.messages("turn.start")
    ] == expected


async def test_rollover_buffers_spaces_until_more_speech():
    ws = _Socket(max_turn_characters=5)
    async with _tts(_http(ws)) as provider, provider.stream(conn_options=_NO_RETRY) as stream:
        stream.push_text("Hello ")
        stream.push_text("more  ")
        stream.end_input()
        assert [ev async for ev in stream]
    assert [m["text"] for m in ws.messages("text.append")] == ["Hello", " more"]
    assert len(ws.messages("turn.start")) == 2


async def test_prewarm_and_whitespace_open_no_connection():
    http = _http(_Socket())
    async with _tts(http) as provider:
        provider.prewarm()
        await asyncio.sleep(0)
        assert not await _collect(provider, " \n")
    http.ws_connect.assert_not_awaited()


@pytest.mark.virtual_time
@pytest.mark.parametrize("code", ["CAPACITY_EXCEEDED", "AUTH_SESSION_EXPIRED"])
async def test_rejected_admission_retries_only_before_submitting_text(code):
    ws, next_ws = _Socket(), _Socket()
    ws.push("error", code=code)
    http = _http(ws, next_ws)
    async with (
        _tts(http) as provider,
        provider.stream(conn_options=APIConnectOptions(max_retry=1)) as stream,
    ):
        stream.push_text("Hello.")
        stream.end_input()
        assert [ev async for ev in stream]
    assert ws.closed and not ws.messages("text.append")
    assert len(next_ws.messages("text.append")) == 1


@pytest.mark.virtual_time
@pytest.mark.parametrize("streaming", [True, False])
async def test_long_cooldown_allows_immediate_fallback_and_blocks_recovery_probes(streaming):
    busy, recovered, backup = _Socket(), _Socket(), _Socket()
    busy.push("error", code="RATE_LIMITED", meta={"retry_after_seconds": 15})
    http = _http(busy, recovered)
    loop = asyncio.get_running_loop()
    start = loop.time()
    async with _tts(http) as primary, _tts(_http(backup)) as secondary:
        async with tts.FallbackAdapter([primary, secondary]) as adapter:
            if streaming:
                async with adapter.stream() as stream:
                    stream.push_text("Hello.")
                    stream.end_input()
                    assert [ev async for ev in stream]
            else:
                assert await _collect(adapter)
            assert loop.time() - start < 1
            assert len(backup.messages("text.append")) == 1
        with pytest.raises(APIStatusError) as error:
            await _collect(primary)
        assert error.value.status_code == 429
        assert 14 <= error.value.body["retry_after"] <= 15
        http.ws_connect.assert_awaited_once()
        await asyncio.sleep(15)
        assert await _collect(primary)
    assert len(recovered.messages("text.append")) == 1


@pytest.mark.virtual_time
async def test_concurrent_request_respects_cooldown_during_local_retry():
    busy, recovered = _Socket(), _Socket()
    busy.push("error", code="RATE_LIMITED", meta={"retry_after_ms": 250})
    http = _http(busy, recovered)
    async with _tts(http) as provider:
        reply = asyncio.create_task(_collect(provider, "First.", APIConnectOptions(max_retry=1)))
        await asyncio.sleep(0.05)
        with pytest.raises(APIStatusError) as error:
            await _collect(provider, "Probe.")
        assert error.value.status_code == 429
        assert error.value.body["retry_after"] == pytest.approx(0.2)
        assert await reply == _PCM
    assert http.ws_connect.await_count == 2
    assert [m["text"] for m in recovered.messages("text.append")] == ["First."]


@pytest.mark.virtual_time
async def test_retry_unsent_remainder_only_and_respect_cooldown():
    first, second = _Socket(max_turn_characters=5), _Socket()
    original = first.send_json

    async def reject_next_turn(data):
        await original(data)
        if data["type"] == "turn.end":
            first.push("error", code="RATE_LIMITED", meta={"retry_after_ms": 250})

    first.send_json = reject_next_turn
    loop = asyncio.get_running_loop()
    start = loop.time()
    async with _tts(_http(first, second)) as provider:
        assert await _collect(provider, "Hello again.", APIConnectOptions(max_retry=1)) == _PCM * 2
    assert loop.time() - start == pytest.approx(0.25, abs=0.01)
    assert [e["text"] for e in first.messages("text.append")] == ["Hello"]
    assert [e["text"] for e in second.messages("text.append")] == [" again."]


@pytest.mark.virtual_time
@pytest.mark.parametrize(("status", "retries"), [(429, 0), (429, 1), (499, 1)])
async def test_handshake_retry_after_only_delays_an_actual_retry(status, retries):
    rejection = aiohttp.WSServerHandshakeError(
        Mock(), (), status=status, headers={"Retry-After": "1"}
    )
    http = _http(rejection, _Socket())
    loop = asyncio.get_running_loop()
    start = loop.time()
    async with _tts(http) as provider:
        if status == 499:
            assert not await _collect(provider, options=APIConnectOptions(max_retry=retries))
        elif retries:
            assert await _collect(provider, options=APIConnectOptions(max_retry=retries))
        else:
            with pytest.raises(APIStatusError) as error:
                await _collect(provider)
            assert error.value.status_code == 429
    attempts = retries if status == 429 else 0
    assert loop.time() - start == pytest.approx(attempts, abs=0.01)
    assert http.ws_connect.await_count == 1 + attempts


@pytest.mark.virtual_time
@pytest.mark.parametrize("partial", [False, True])
async def test_no_replay_on_server_failure_after_append(partial):
    ws = _Socket()

    def fail():
        if partial:
            ws.audio()
        ws.push("error", code="UPSTREAM_TIMEOUT", message="private input")

    ws.on_append = fail
    http = _http(ws)
    async with _tts(http) as provider:
        with pytest.raises(APIStatusError, match="UPSTREAM_TIMEOUT") as error:
            await _collect(provider, options=APIConnectOptions(max_retry=1))
    assert not error.value.retryable and "private input" not in str(error.value)
    http.ws_connect.assert_awaited_once()


@pytest.mark.virtual_time
async def test_receive_failure_while_waiting_for_more_input():
    ws = _Socket()
    ws.on_append = lambda: ws.push("error", code="VALIDATION_ERROR")
    async with _tts(_http(ws)) as provider, provider.stream(conn_options=_NO_RETRY) as stream:
        stream.push_text("Still writing")
        with pytest.raises(APIStatusError, match="VALIDATION_ERROR"):
            await anext(stream)


@pytest.mark.virtual_time
async def test_missing_turn_completion_times_out_without_replay():
    ws = _Socket()
    original = ws.send_json

    async def send(data):
        if data["type"] != "turn.end":
            await original(data)

    ws.send_json = send
    async with _tts(_http(ws)) as provider:
        with pytest.raises(APITimeoutError):
            await _collect(provider, options=APIConnectOptions(timeout=0.05, max_retry=1))
    assert ws.closed
    assert len(ws.messages("turn.start")) == 1


@pytest.mark.parametrize("pcm", [b"", b"\x00"])
async def test_missing_or_incomplete_audio_is_not_success(pcm):
    ws = _Socket()

    def invalid_audio():
        ws.push("audio.started")
        ws.pcm(pcm)

    ws.on_append = invalid_audio
    async with _tts(_http(ws)) as provider:
        with pytest.raises(APIConnectionError, match="incomplete"):
            await _collect(provider)


@pytest.mark.parametrize("field", ["max_turn_characters", "max_append_bytes"])
async def test_invalid_limits_close_before_turn(field):
    ws = _Socket(**{field: 0})
    async with _tts(_http(ws)) as provider:
        with pytest.raises(APIConnectionError, match=field):
            await _collect(provider)
    assert ws.closed and not ws.sent


@pytest.mark.virtual_time
async def test_queued_request_respects_a_handshake_cooldown():
    async def reject(*args, **kwargs):
        await asyncio.sleep(0.1)
        raise aiohttp.WSServerHandshakeError(Mock(), (), status=429, headers={"Retry-After": "15"})

    http = _http()
    http.ws_connect.side_effect = reject
    async with _tts(http) as provider:
        results = await asyncio.gather(
            _collect(provider), _collect(provider), return_exceptions=True
        )
    assert all(isinstance(e, APIStatusError) and e.status_code == 429 for e in results)
    http.ws_connect.assert_awaited_once()
