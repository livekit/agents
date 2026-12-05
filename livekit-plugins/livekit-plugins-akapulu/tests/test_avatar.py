"""Hermetic checks for AvatarSession source (no room / no network)."""

from pathlib import Path

_AVATAR = (
    Path(__file__).resolve().parents[1] / "livekit" / "plugins" / "akapulu" / "avatar.py"
).read_text()


def test_avatar_skips_publish_when_room_closed() -> None:
    if "def _room_can_publish(self)" not in _AVATAR:
        raise RuntimeError("avatar missing _room_can_publish")
    publish_speaking = _AVATAR.split("async def _publish_speaking(", 1)[1].split(
        "async def _send_speaking(", 1
    )[0]
    if "_room_can_publish()" not in publish_speaking:
        raise RuntimeError("_publish_speaking does not gate on _room_can_publish")
    if "speaking skipped (room closed)" not in publish_speaking:
        raise RuntimeError("_publish_speaking does not skip when room is closed")
    publish_status = _AVATAR.split("async def _publish_status(", 1)[1].split(
        "async def _read_control_status(", 1
    )[0]
    if "_room_can_publish()" not in publish_status:
        raise RuntimeError("_publish_status does not gate on _room_can_publish")
    if "status skipped (room closed)" not in publish_status:
        raise RuntimeError("_publish_status does not skip when room is closed")


def test_avatar_aclose_unblocks_idle_and_closes_audio_first() -> None:
    aclose = _AVATAR.split("async def aclose(self) -> None:", 1)[1]
    if "self._idle_event.set()" not in aclose:
        raise RuntimeError("aclose does not unblock idle wait on hangup")
    if "self._audio_ready.set()" not in aclose or "self._call_ready.set()" not in aclose:
        raise RuntimeError("aclose does not unblock ready waits on hangup")
    audio_close_at = aclose.find("self._audio_ws.close()")
    main_cancel_at = aclose.find("cancel_and_wait(self._main_atask)")
    if audio_close_at < 0 or main_cancel_at < 0:
        raise RuntimeError("aclose missing audio close or main-task cancel")
    if audio_close_at > main_cancel_at:
        raise RuntimeError("aclose must close audio socket before cancelling main task")


def test_avatar_watches_subscribed_track_not_camera_source_filter() -> None:
    watch = _AVATAR.split("async def _watch_avatar_video(", 1)[1].split(
        "async def wait_until_call_ready(", 1
    )[0]
    if "VideoStream.from_participant" in watch:
        raise RuntimeError(
            "_watch_avatar_video still uses from_participant (misses SOURCE_UNKNOWN publishes)"
        )
    if "VideoStream.from_track" not in watch:
        raise RuntimeError("avatar does not decode Avatar video via from_track")
    if "_subscribed_avatar_video_track" not in _AVATAR:
        raise RuntimeError("avatar does not wait for a subscribed Avatar video track")
    if "set_subscribed(True)" not in _AVATAR:
        raise RuntimeError("avatar does not force-subscribe Avatar video")
    if "watch ended without call_is_ready" not in _AVATAR:
        raise RuntimeError("wait_until_call_ready does not surface watch exit")


def test_avatar_uses_shared_call_helpers() -> None:
    if "mint_avatar_token(" not in _AVATAR:
        raise RuntimeError("avatar does not mint via mint_avatar_token")
    if "post_akapulu_livekit_session(" not in _AVATAR:
        raise RuntimeError("avatar does not connect via post_akapulu_livekit_session")
    if "async def _post_connect(" in _AVATAR:
        raise RuntimeError("avatar still has inline _post_connect")


def test_avatar_uses_session_id_not_landing_name() -> None:
    if "conversation_session_id" in _AVATAR:
        raise RuntimeError("avatar still uses conversation_session_id")
    if "session_id: NotGivenOr[str]" not in _AVATAR:
        raise RuntimeError("avatar missing session_id ctor arg")
    if "Landing path" in _AVATAR or "Landing already" in _AVATAR:
        raise RuntimeError("avatar still documents a landing path")
    if "_preset_session_id" in _AVATAR:
        raise RuntimeError("avatar still uses _preset_session_id")
    if "api_url: NotGivenOr" in _AVATAR or "api_key: NotGivenOr" in _AVATAR:
        raise RuntimeError("avatar still accepts api_url/api_key ctor args")
    if "livekit_api_key: NotGivenOr" in _AVATAR:
        raise RuntimeError("start still accepts LiveKit secret kwargs")


def test_avatar_tells_worker_call_ready() -> None:
    mark = _AVATAR.split("async def _mark_call_ready(", 1)[1].split("def _on_video_watch_done(", 1)[
        0
    ]
    if '{"type": "call_ready"}' not in mark:
        raise RuntimeError("_mark_call_ready does not send call_ready on the audio socket")
    if "_send_or_queue" not in mark:
        raise RuntimeError("_mark_call_ready does not send call_ready via _send_or_queue")
    send_at = mark.find("_send_or_queue")
    set_at = mark.find("self._call_ready.set()")
    if send_at < 0 or set_at < 0:
        raise RuntimeError("_mark_call_ready missing send or _call_ready.set")
    if send_at > set_at:
        raise RuntimeError("_mark_call_ready must send call_ready before setting _call_ready")


def test_publish_status_honors_body_ready_before_event() -> None:
    """_mark_call_ready publishes before _call_ready.set(); STATUS_TOPIC must still say true."""
    publish = _AVATAR.split("async def _publish_status(", 1)[1].split(
        "async def _read_control_status(", 1
    )[0]
    if "ready_out = self._call_ready.is_set() or ready is True" not in publish:
        raise RuntimeError(
            "_publish_status must treat body call_is_ready True as ready "
            "(publish happens before _call_ready.set)"
        )
    if '"call_is_ready": ready_out' not in publish:
        raise RuntimeError("_publish_status payload must use ready_out")


def test_wait_until_call_ready_does_not_cancel_watch_on_ready() -> None:
    wait = _AVATAR.split("async def wait_until_call_ready(", 1)[1].split(
        "async def _publish_status(", 1
    )[0]
    if "if self._call_ready.is_set():" not in wait:
        raise RuntimeError("wait_until_call_ready does not special-case the ready path")
    _before, rest = wait.split("if self._call_ready.is_set():", 1)
    ready_path, after_ready = rest.split("for task in pending:", 1)
    if "if self._ready_emitted:" not in ready_path:
        raise RuntimeError(
            "wait_until_call_ready must require _ready_emitted for success "
            "(worker loss also sets _call_ready)"
        )
    if "return" not in ready_path.split("if self._ready_emitted:", 1)[1]:
        raise RuntimeError("wait_until_call_ready ready path must return before cancelling pending")
    if "worker lost before call_is_ready" not in ready_path:
        raise RuntimeError("wait_until_call_ready must raise when woken without _ready_emitted")
    if "ready_wait.cancel()" not in ready_path:
        raise RuntimeError("wait_until_call_ready ready path should only cancel ready_wait")
    if "task.cancel()" in ready_path or "_video_watch_atask" in ready_path:
        raise RuntimeError("wait_until_call_ready ready path must not cancel the video watch")
    if "task.cancel()" not in after_ready:
        raise RuntimeError("wait_until_call_ready failure path must still cancel pending tasks")
    if "if not self._call_ready.is_set() or not self._ready_emitted:" not in after_ready:
        raise RuntimeError(
            "wait_until_call_ready timeout path must require both _call_ready and _ready_emitted"
        )


def test_audio_url_rejects_plaintext_when_control_is_tls() -> None:
    main = _AVATAR.split("async def _main_task(", 1)[1].split("async def aclose(", 1)[0]
    if 'worker_wss.startswith("wss://")' not in main:
        raise RuntimeError("_main_task must reject ws:// audio when control is wss://")
    if "audio URL must use wss://" not in main:
        raise RuntimeError("_main_task missing plaintext audio rejection error")
    forward = main.split("async def _forward_audio()", 1)[1].split("async def _recv_audio()", 1)[0]
    if "not self._ready_emitted" not in forward:
        raise RuntimeError("_forward_audio must exit when woken without _ready_emitted")


def test_clear_buffer_finishes_pending_even_before_forward() -> None:
    if "def _finish_pending_playback(" not in _AVATAR:
        raise RuntimeError("avatar missing _finish_pending_playback")
    clear = _AVATAR.split("def _on_clear_buffer(", 1)[1].split("def _resample_audio(", 1)[0]
    if "_finish_pending_playback(interrupted=True)" not in clear:
        raise RuntimeError("_on_clear_buffer does not finish pending playback")
    if (
        "if self._audio_playing or self._bot_speaking:"
        in clear.split("_finish_pending_playback", 1)[0]
    ):
        raise RuntimeError("_on_clear_buffer still gates finish on playing/speaking only")
    finish = _AVATAR.split("def _finish_pending_playback(", 1)[1].split("def _on_clear_buffer(", 1)[
        0
    ]
    if "_pending_playback_count" not in finish:
        raise RuntimeError("_finish_pending_playback does not check pending playback count")
    if "_reported_playback_position(interrupted=interrupted)" not in finish:
        raise RuntimeError("_finish_pending_playback must use _reported_playback_position")
    if "else 0.0" not in finish and ": 0.0" not in finish:
        raise RuntimeError("_finish_pending_playback must use 0.0 for unstarted segments")
    reported = _AVATAR.split("def _reported_playback_position(", 1)[1].split(
        "def _reset_playback_state(", 1
    )[0]
    if "min(sent, heard)" not in reported:
        raise RuntimeError(
            "interrupt playback position must cap sent PCM by wall-clock heard estimate"
        )
    if "_playback_started_at" not in _AVATAR:
        raise RuntimeError("avatar missing _playback_started_at for heard estimate")


def test_worker_transport_close_interrupts_session_then_raises() -> None:
    if "async def _on_worker_transport_lost(" not in _AVATAR:
        raise RuntimeError("avatar missing _on_worker_transport_lost")
    lost = _AVATAR.split("async def _on_worker_transport_lost(", 1)[1].split(
        "def _resample_audio(", 1
    )[0]
    if "await session.interrupt(force=True)" not in lost:
        raise RuntimeError("worker transport loss must interrupt the AgentSession speech handle")
    if "session.shutdown(drain=False)" not in lost:
        raise RuntimeError(
            "worker transport loss must shutdown the AgentSession so later "
            "replies do not hang on QueueAudioOutput wait_for_playout"
        )
    if "_data_ch.close()" not in lost:
        raise RuntimeError("worker transport loss must close the audio queue channel")
    if "_drain_pending_after_worker_loss" not in lost:
        raise RuntimeError(
            "worker transport loss must drain pending playout after the queue closes"
        )
    if "_finish_pending_playback(interrupted=True)" not in lost:
        raise RuntimeError(
            "worker transport loss must still finish pending playout if interrupt fails"
        )
    if "_idle_event.set()" in lost:
        raise RuntimeError("worker transport loss must not wake the forwarder idle path")
    watch_done = _AVATAR.split("def _on_video_watch_done(", 1)[1].split(
        "async def _find_avatar_participant(", 1
    )[0]
    if "_on_worker_transport_lost" not in watch_done:
        raise RuntimeError(
            "video watch failure must call _on_worker_transport_lost "
            "(otherwise _forward_audio waits on _call_ready forever)"
        )
    main = _AVATAR.split("async def _main_task(", 1)[1].split("async def aclose(", 1)[0]
    if "await self._on_worker_transport_lost()" not in main:
        raise RuntimeError("_main_task does not call _on_worker_transport_lost")
    if "_WorkerTransportClosed" not in main:
        raise RuntimeError("_main_task does not raise _WorkerTransportClosed")
    wait_block = main.split("return_when=asyncio.FIRST_COMPLETED)", 1)[1]
    cancel_at = wait_block.find("await utils.aio.cancel_and_wait(*pending)")
    lost_at = wait_block.find("await self._on_worker_transport_lost()")
    error_at = wait_block.find("if first_error is not None:")
    if cancel_at < 0 or lost_at < 0 or error_at < 0:
        raise RuntimeError("_main_task must cancel pending, re-raise first_error, then handle loss")
    if not (cancel_at < error_at < lost_at):
        raise RuntimeError(
            "cancel siblings before re-raising task errors / transport-loss handling"
        )
    aclose = _AVATAR.split("async def aclose(", 1)[1]
    if "_finish_pending_playback(interrupted=True)" not in aclose:
        raise RuntimeError("aclose does not finish pending playback")
    if "self._agent_session = None" in aclose.split("await super().aclose()", 1)[0]:
        raise RuntimeError("aclose must not clear base _agent_session before super().aclose()")
    start = _AVATAR.split("async def start(", 1)[1].split("def _finish_pending_playback(", 1)[0]
    if "self._agent_session = agent_session" in start:
        raise RuntimeError(
            "start must not reassign base-owned _agent_session after super().start()"
        )


if __name__ == "__main__":
    test_avatar_skips_publish_when_room_closed()
    test_avatar_aclose_unblocks_idle_and_closes_audio_first()
    test_avatar_watches_subscribed_track_not_camera_source_filter()
    test_avatar_uses_shared_call_helpers()
    test_avatar_tells_worker_call_ready()
    test_wait_until_call_ready_does_not_cancel_watch_on_ready()
    test_audio_url_rejects_plaintext_when_control_is_tls()
    test_avatar_uses_session_id_not_landing_name()
    test_clear_buffer_finishes_pending_even_before_forward()
    test_worker_transport_close_interrupts_session_then_raises()
    print("ok")
