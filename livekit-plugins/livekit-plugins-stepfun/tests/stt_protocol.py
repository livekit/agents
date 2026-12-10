"""StepAudio bidirectional ASR over WebSocket in manual-commit mode."""

import base64

from tests.stt_harness.protocol import Protocol, Provider
from tests.stt_harness.server import json_message


class StepAudio(Protocol):
    async def open(self, request):
        assert request.path == "/v1/realtime/asr/stream"
        assert request.headers["Authorization"] == "Bearer test-key"
        self.connection.send({"type": "session.created", "meta": {"session_id": "test"}})

    async def receive(self, message):
        peer = self.connection
        event = json_message(message)
        assert event["event_id"]
        match event["type"]:
            case "session.update":
                audio_input = event["session"]["audio"]["input"]
                assert audio_input["format"] == {
                    "type": "pcm",
                    "codec": "pcm_s16le",
                    "rate": 16000,
                    "bits": 16,
                    "channel": 1,
                }
                assert audio_input["transcription"]["model"] == "stepaudio-2.5-asr-stream"
                assert "turn_detection" not in audio_input
                self.configured = True
                peer.send({"type": "session.updated", "meta": {"session_id": "test"}})
            case "input_audio_buffer.append":
                await peer.accept_audio(base64.b64decode(event["audio"], validate=True))
            case "input_audio_buffer.commit":
                assert self.configured
                item_id = f"item-{peer.final_index}"
                await peer.acknowledge({"type": "input_audio_buffer.committed", "item_id": item_id})
                if peer.final_offset < len(peer.audio):
                    peer.send(
                        {
                            "type": "conversation.item.created",
                            "item": {"id": item_id, "status": "in_progress"},
                        }
                    )
                await peer.finalize()
            case kind:
                raise AssertionError(f"unexpected StepAudio message: {kind}")

    async def finish_turn(self):
        # The client's flush sends the commit; the server does not commit here.
        pass

    async def send_transcript(self, result):
        event = {"item_id": f"item-{result.index}", "content_index": 0, "language": "en"}
        if result.final:
            event.update(
                type="conversation.item.input_audio_transcription.completed", transcript=result.text
            )
        else:
            event.update(type="conversation.item.input_audio_transcription.delta", text=result.text)
        self.connection.send(event, final=result.final)


def create_stt(server, monkeypatch):
    from livekit.plugins.stepfun import STT

    return STT(
        api_key="test-key",
        base_url=server.ws_url,
        http_session=server.client_session(),
        server_vad=False,
    )


PROVIDERS = (
    Provider(
        "stepfun",
        StepAudio,
        create_stt,
        ("https://platform.stepfun.ai/docs/en/api-reference/audio/asr-stream",),
        pools_connections=True,
        supports_prewarm=True,
        completion_on_close=False,
        progress_requires_final=True,
        live_constructor="livekit.plugins.stepfun:STT",
        required_env=("STEPFUN_API_KEY",),
        live_options={"server_vad": False},
    ),
)
