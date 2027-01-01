import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, TypeVar

from pydantic import GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema

ATTRIBUTE_TRANSCRIPTION_SEGMENT_ID = "lk.segment_id"
ATTRIBUTE_TRANSCRIPTION_TRACK_ID = "lk.transcribed_track_id"
ATTRIBUTE_TRANSCRIPTION_FINAL = "lk.transcription_final"
ATTRIBUTE_TRANSCRIPTION_LANGUAGE = "lk.transcription_language"
"""
The language a transcription segment is in, as a code such as ``"es"``, when it is known.
Set where one track carries transcripts in more than one language, such as a speaker's own
words and their translation.
"""
ATTRIBUTE_TRANSCRIPTION_EXPRESSION = "lk.expression"
"""
The expression (delivery/emotion) the agent used for a transcription segment, surfaced so
the frontend can react to it, when expressive markup is stripped from the transcript. The
value is a JSON object ``{"value": ...}`` carrying the segment's leading expression — the
``<expression>`` tag for Inworld/ElevenLabs v3 or the ``<emotion>`` tag for Cartesia, e.g.
``{"value": "speak happy"}``. A JSON object (rather than a bare string) so the shape can
gain fields later without breaking parsers.
"""
ATTRIBUTE_PUBLISH_ON_BEHALF = "lk.publish_on_behalf"
"""
The identity of the agent participant that an avatar worker is publishing on behalf of.
"""
ATTRIBUTE_AGENT_STATE = "lk.agent.state"
"""
The state of the agent, stored in the agent's attributes.
This can be retrieved on the client side by using `RemoteParticipant.attributes`.

With components-js, this can be easily retrieved using:

```js
const { state, ... } = useVoiceAssistant();
```
"""

ATTRIBUTE_AGENT_NAME = "lk.agent.name"
"""
The name of the agent, stored in the agent's attributes.
This is set when the agent joins a room and can be used to identify the agent type.
"""

ATTRIBUTE_SIMULATOR = "lk.simulator"
"""
Indicates that the participant is a simulator for testing purposes.
When set to "true", the agent will skip audio input/output processing.
"""

ATTRIBUTE_SIMULATOR_DISPATCH = "lk.simulator.dispatch"
"""
The job attribute carrying the run's protojson ``SimulationDispatch``,
delivered with the agent dispatch and read by
``JobContext.simulation_context()``.
"""

ATTRIBUTE_SIMULATION_ENABLED = "lk.simulation.enabled"
"""Telemetry metadata key marking the session as a simulation."""

ATTRIBUTE_SIMULATION_RUN_ID = "lk.simulation.run_id"
"""Telemetry metadata key naming the simulation run this session belongs to.

Sits alongside :data:`ATTRIBUTE_SIMULATION_ENABLED`: the boolean says a session is
synthetic, this says which run it came from, so a run's sessions can be aggregated
without resolving each one's room first.
"""

ATTRIBUTE_SIMULATION_JOB_ID = "lk.simulation.job_id"
"""Telemetry metadata key naming the simulation run job (one scenario) behind the
session."""

ATTRIBUTE_REDACTION_ENABLED = "lk.redaction.enabled"
"""Telemetry metadata key requesting PII redaction for the session."""

_RECORDING_OPTION_KEYS = ("audio", "traces", "logs", "transcript")


def recording_enabled(options: Mapping[str, object]) -> bool:
    return any(options.get(key, False) for key in _RECORDING_OPTION_KEYS)


TOPIC_CHAT = "lk.chat"
TOPIC_TRANSCRIPTION = "lk.transcription"

CLIENT_PROTOCOL_TRANSCRIPTION_STREAMS = 3
"""Minimum ``ParticipantInfo.client_protocol`` of a client that rebuilds transcription
events from ``lk.transcription`` text streams and ignores the deprecated ``rtc.Transcription``
data packet. While any considered participant is below this, the legacy packet is still
published. The value is defined by the client SDKs (``client-sdk-js`` ``src/version.ts``)."""

USERDATA_TIMED_TRANSCRIPT = "lk.timed_transcripts"
"""
The key for the timed transcripts in the audio frame userdata.
"""

USERDATA_TTS_STARTED_TIME = "lk.tts_started_time"
"""
The key for the time (``time.perf_counter()``) at which the synthesized text was first
sent to the TTS provider, attached to the audio frame userdata. Used to compute TTFB
without attributing upstream (e.g. LLM streaming) latency to the TTS.
"""

USERDATA_SYNTHETIC_SILENCE = "lk.synthetic_silence"
"""
The key marking silence that no participant sent, such as the one RoomIO ends a track with,
in the audio frame userdata.
"""


_T = TypeVar("_T")


class FlushSentinel:
    pass


class NotGiven:
    __slots__ = ()

    def __bool__(self) -> Literal[False]:
        return False

    def __repr__(self) -> str:
        return "NOT_GIVEN"

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        return core_schema.is_instance_schema(cls)


NotGivenOr: TypeAlias = _T | NotGiven
NOT_GIVEN = NotGiven()


@dataclass(frozen=True)
class APIConnectOptions:
    max_retry: int = 3
    """
    Maximum number of retries to connect to the API.
    """

    retry_interval: float = 2.0
    """
    Interval between retries to connect to the API in seconds.
    """

    timeout: float = 10.0
    """
    Timeout for connecting to the API in seconds.
    """

    liveness_timeout: float = 6.0
    """
    Maximum time, in seconds, without inbound transport activity before the connection fails.
    Incoming data, PING, and PONG frames reset this timer. An idle connection is probed
    after one-third of this interval.

    Supported by streaming STT providers that use the framework WebSocket monitor.
    """

    final_response_timeout: float = 10.0
    """
    Maximum time, in seconds, for streaming STT final responses after audio sending
    finishes. This is independent of connection and transport liveness timeouts.
    """

    def __post_init__(self) -> None:
        if self.max_retry < 0:
            raise ValueError("max_retry must be greater than or equal to 0")

        if self.retry_interval < 0:
            raise ValueError("retry_interval must be greater than or equal to 0")

        if self.timeout < 0:
            raise ValueError("timeout must be greater than or equal to 0")

        if not math.isfinite(self.final_response_timeout) or self.final_response_timeout <= 0:
            raise ValueError("final_response_timeout must be a finite number greater than 0")

        if not math.isfinite(self.liveness_timeout) or self.liveness_timeout <= 0:
            raise ValueError("liveness_timeout must be a finite number greater than 0")

    def _interval_for_retry(self, num_retries: int) -> float:
        """
        Return the interval for the given number of retries.

        The first retry is immediate, and then uses specified retry_interval
        """
        if num_retries == 0:
            return 0.1
        return self.retry_interval


DEFAULT_API_CONNECT_OPTIONS = APIConnectOptions()


class TimedString(str):
    """A string with optional start and end timestamps for word-level alignment.

    Attributes:
        start_time: Word start time in seconds (NOT_GIVEN when unavailable).
        end_time: Word end time in seconds (NOT_GIVEN when unavailable).
        confidence: Per-word confidence score (NOT_GIVEN when unavailable).
        start_time_offset: Offset in seconds relative to the start of the audio
            input stream or session. Used by STT plugins to align words against
            the session timeline (NOT_GIVEN when unavailable).
        speaker_id: Speaker identifier when the provider supports diarization.
            Uses ``str | None`` rather than ``NotGivenOr[str]`` because the
            absence of a speaker is a routine, expected case across all
            providers — not a "not given" boundary condition — and downstream
            consumers gate on ``speaker_id is None`` rather than ``is_given``.
    """

    start_time: NotGivenOr[float]
    end_time: NotGivenOr[float]
    confidence: NotGivenOr[float]
    start_time_offset: NotGivenOr[float]
    speaker_id: str | None

    def __new__(
        cls,
        text: str,
        start_time: NotGivenOr[float] = NOT_GIVEN,
        end_time: NotGivenOr[float] = NOT_GIVEN,
        confidence: NotGivenOr[float] = NOT_GIVEN,
        start_time_offset: NotGivenOr[float] = NOT_GIVEN,
        speaker_id: str | None = None,
    ) -> "TimedString":
        obj = super().__new__(cls, text)
        obj.start_time = start_time
        obj.end_time = end_time
        obj.confidence = confidence
        obj.start_time_offset = start_time_offset
        obj.speaker_id = speaker_id
        return obj
