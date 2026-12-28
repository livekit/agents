"""Krisp AI Caller Detection connector for LiveKit.

A hidden agent that joins a call next to the voice bot, streams the caller's audio to the
Krisp AI Caller Detection API, publishes one result, and leaves.

    caller ──SIP──▶ LiveKit room ◀── voice bot
                        ▲
                        │ hidden, subscribes to the caller only
                    connector ──▶ Krisp API
                        │
                        ├─▶ room data message (topic "krisp.caller_detection")
                        └─▶ OpenTelemetry span + event

The connector applies no threshold and takes no action on the call. Whoever receives the
result decides what to do with it. See README.md for setup.

Run with:
    python connector.py dev      # development
    python connector.py start    # production
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any

from dotenv import load_dotenv

from livekit import rtc
from livekit.agents import AgentServer, AutoSubscribe, JobContext, WorkerPermissions, cli
from livekit.agents.telemetry import set_tracer_provider, tracer
from livekit.plugins import krisp

load_dotenv()

logger = logging.getLogger("krisp-caller-detection")

AGENT_NAME = os.getenv("KRISP_AICD_AGENT_NAME", "krisp-caller-detection")
TOPIC = "krisp.caller_detection"
SPAN_NAME = "krisp.caller_detection"
EVENT_NAME = "krisp.caller_detection.result"

# How long to wait for the caller to join before giving up on the room.
CALLER_JOIN_TIMEOUT = float(os.getenv("KRISP_AICD_CALLER_JOIN_TIMEOUT", "60"))

_KINDS = {
    "sip": rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
    "standard": rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD,
}


def _caller_kinds() -> list[rtc.ParticipantKind.ValueType]:
    """Participant kinds treated as the caller. ``sip`` in production.

    Set ``KRISP_AICD_CALLER_KINDS=sip,standard`` to test from a browser or the Agents
    Playground without a phone number.
    """
    names = [n.strip().lower() for n in os.getenv("KRISP_AICD_CALLER_KINDS", "sip").split(",")]
    unknown = [n for n in names if n not in _KINDS]
    if unknown:
        raise ValueError(f"KRISP_AICD_CALLER_KINDS: unknown kind(s) {unknown}")
    return [_KINDS[n] for n in names]


def _setup_otel() -> Any | None:
    """Export traces over OTLP when an endpoint is configured; otherwise do nothing."""
    if not (
        os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    ):
        return None

    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    # The exporter reads its endpoint and headers from the OTEL_EXPORTER_OTLP_* variables.
    resource = Resource.create(
        {"service.name": os.getenv("OTEL_SERVICE_NAME", "krisp-caller-detection")}
    )
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    # Nothing this connector emits is personal data, so there is nothing to allow.
    set_tracer_provider(provider, allow_pii=False)
    return provider


trace_provider = _setup_otel()

server = AgentServer(
    permissions=WorkerPermissions(
        can_publish=False,  # never sends audio into the call
        can_subscribe=True,
        can_publish_data=True,  # needed to deliver the result
        can_update_metadata=False,
        hidden=True,  # other participants don't see it
    ),
)


async def _caller_audio_track(
    room: rtc.Room, caller: rtc.RemoteParticipant
) -> rtc.RemoteAudioTrack:
    """Subscribe to the caller's audio, and to nothing else in the room."""
    loop = asyncio.get_running_loop()
    subscribed: asyncio.Future[rtc.RemoteAudioTrack] = loop.create_future()

    def is_caller_audio(
        pub: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant
    ) -> bool:
        return participant.identity == caller.identity and pub.kind == rtc.TrackKind.KIND_AUDIO

    def on_published(pub: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant) -> None:
        if is_caller_audio(pub, participant):
            pub.set_subscribed(True)

    def on_subscribed(
        track: rtc.Track, pub: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant
    ) -> None:
        if (
            is_caller_audio(pub, participant)
            and isinstance(track, rtc.RemoteAudioTrack)
            and not subscribed.done()
        ):
            subscribed.set_result(track)

    room.on("track_published", on_published)
    room.on("track_subscribed", on_subscribed)
    try:
        for pub in caller.track_publications.values():
            if pub.kind != rtc.TrackKind.KIND_AUDIO:
                continue
            if isinstance(pub.track, rtc.RemoteAudioTrack):
                return pub.track
            pub.set_subscribed(True)
        return await subscribed
    finally:
        room.off("track_published", on_published)
        room.off("track_subscribed", on_subscribed)


async def _pump_audio(
    room: rtc.Room, caller: rtc.RemoteParticipant, stream: krisp.CallerDetectionStream
) -> None:
    """Feed the caller's audio to the detection stream until the track ends."""
    try:
        track = await _caller_audio_track(room, caller)
        # LiveKit resamples to the 16 kHz mono the API needs. The audio is never stored.
        audio = rtc.AudioStream.from_track(
            track=track, sample_rate=16000, num_channels=1, frame_size_ms=20
        )
        try:
            async for event in audio:
                stream.push_frame(event.frame)
        finally:
            await audio.aclose()
    finally:
        # The track ended or the caller left: ask the API for its final verdict.
        stream.end_input()


async def _screen(room: rtc.Room, caller: rtc.RemoteParticipant) -> krisp.CallerDetectionResult:
    """Run one detection session for ``caller``. Never raises."""
    try:
        detector = krisp.AICallerDetector(mode="screening")
    except ValueError:
        logger.error("KRISP_API_KEY is not set; reporting an unknown verdict")
        return krisp.CallerDetectionResult(
            verdict="unknown", synthetic_score=None, reason="not_configured"
        )

    def on_disconnected(participant: rtc.RemoteParticipant) -> None:
        if participant.identity == caller.identity:
            stream.end_input()

    # The room name identifies the call. The SIP identity and attributes can hold the
    # caller's phone number, so they are never sent, logged or put in events.
    stream = detector.stream(metadata={"room": room.name})
    pump = asyncio.create_task(_pump_audio(room, caller, stream))
    room.on("participant_disconnected", on_disconnected)
    try:
        return await stream.result()
    except Exception:
        logger.exception("caller detection failed")
        return krisp.CallerDetectionResult(
            verdict="unknown", synthetic_score=None, reason="client_error"
        )
    finally:
        room.off("participant_disconnected", on_disconnected)
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
        await stream.aclose()


def result_payload(result: krisp.CallerDetectionResult, room_name: str) -> dict[str, Any]:
    """The JSON body of the data message. This is the contract with the receiver."""
    return {**result.to_dict(), "room": room_name}


def result_attributes(result: krisp.CallerDetectionResult, room_name: str) -> dict[str, Any]:
    """The OpenTelemetry attributes of the span and its result event."""
    attributes: dict[str, Any] = {
        "krisp.caller_detection.verdict": result.verdict,
        "krisp.caller_detection.reason": result.reason,
        "krisp.caller_detection.speech_ms": result.speech_ms,
        "krisp.caller_detection.audio_ms": result.audio_ms,
        "krisp.caller_detection.mode": "screening",
        "livekit.room.name": room_name,
    }
    # OpenTelemetry attributes can't be null; an absent score means "no verdict".
    if result.synthetic_score is not None:
        attributes["krisp.caller_detection.synthetic_score"] = result.synthetic_score
    if result.request_id is not None:
        attributes["krisp.caller_detection.request_id"] = result.request_id
    return attributes


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name}

    if trace_provider is not None:

        async def flush_traces() -> None:
            await asyncio.to_thread(trace_provider.force_flush)

        ctx.add_shutdown_callback(flush_traces)

    # Subscribe to nothing by default, so the bot's audio never reaches this process.
    await ctx.connect(auto_subscribe=AutoSubscribe.SUBSCRIBE_NONE)

    try:
        caller = await asyncio.wait_for(
            ctx.wait_for_participant(kind=_caller_kinds()), CALLER_JOIN_TIMEOUT
        )
    except asyncio.TimeoutError:
        logger.warning("no caller joined; leaving the room")
        ctx.shutdown("no caller")
        return

    room_name = ctx.room.name
    with tracer.start_as_current_span(SPAN_NAME) as span:
        result = await _screen(ctx.room, caller)
        attributes = result_attributes(result, room_name)
        span.set_attributes(attributes)
        span.add_event(EVENT_NAME, attributes)

    logger.info(
        "caller detection result",
        extra={
            "verdict": result.verdict,
            "synthetic_score": result.synthetic_score,
            "reason": result.reason,
            "speech_ms": result.speech_ms,
            "request_id": result.request_id,
        },
    )

    if ctx.room.isconnected():
        try:
            await ctx.room.local_participant.publish_data(
                json.dumps(result_payload(result, room_name)), reliable=True, topic=TOPIC
            )
        except Exception:
            # Delivery failing must not affect the call; the OpenTelemetry event still went out.
            logger.exception("could not publish the caller detection result to the room")

    # Screening is done. Leave so the extra agent costs seconds per call, not the whole call.
    ctx.shutdown("screening complete")


if __name__ == "__main__":
    cli.run_app(server)
