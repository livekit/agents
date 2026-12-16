# GENERATED FILE -- DO NOT EDIT.
#
# Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the `#[host(record)]`
# declarations in:
#     rust/crates/lk-agents-abi/src/voice/session.rs
#
# Edit the Rust declaration and re-run `cargo run -p lk-agents-codegen -- --write`. CI regenerates and fails on a
# non-empty diff, so a hand edit here is reverted rather than merged.

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from inspect import get_annotations
from typing import TYPE_CHECKING, TypeAlias

from livekit.agents.voice.io import SpeechHandle

from ..types import NOT_GIVEN

if TYPE_CHECKING:
    from livekit.agents._core import (
        AgentNodes,
        ConsoleIo,
        JobRun,
        RoomAudioInput,
        RoomVideoInput,
        VoiceAgent,
        _core_SessionBinding,
        _core_VoiceStore,
    )
    from livekit.agents._generated.expressive import ExpressiveOptions
    from livekit.agents.inference import AdaptiveInterruptionDetector, TurnDetectorStream
    from livekit.agents.job import JobContext
    from livekit.agents.llm import LLM, Toolset
    from livekit.agents.stt import STT
    from livekit.agents.tts import TTS
    from livekit.agents.vad import VAD
    from livekit.agents.voice._session_bindings import RemoteSessionAccess
    from livekit.agents.voice.agent_session import VoiceSession, _AgentHooks, _DynamicInstructions
    from livekit.agents.voice.avatar import DataStreamAudioOutput
    from livekit.agents.voice.io import AudioInput, AudioOutput, TranscriptionOutput, VideoInput

    from ..types import NotGivenOr
    from .agent_run import FunctionToolInfo
    from .chat_items import ChatItem
    from .delegation import DelegationOptions
    from .keyterms import STTContextOptions
    from .llm_fallback import RealtimeLeg
    from .room_options import RoomIoConfig
    from .tool_options import ToolSpec
    from .turn import TurnHandlingOptions
    from .video_sampler import VoiceActivityVideoSampler
    from .workflows import DtmfEvent


@dataclass(kw_only=True, slots=True)
class VoiceCommandOriginHost:
    pass


@dataclass(kw_only=True, slots=True)
class VoiceCommandOriginTool:
    invocation_id: str
    operation: int
    call_id: str


@dataclass(kw_only=True, slots=True)
class VoiceCommandOriginHook:
    """One of the agent's lifecycle hooks, by its name (`on_enter`, `on_exit`, ..)."""

    hook: str


VoiceCommandOrigin: TypeAlias = (
    VoiceCommandOriginHost | VoiceCommandOriginTool | VoiceCommandOriginHook
)
"""The captured caller of a voice command. Tool call IDs may be reused, so attribution
always includes the invocation and operation that actually issued the command.
"""


@dataclass(kw_only=True, slots=True)
class DtmfTaskOptions:
    num_digits: int
    ask_for_confirmation: bool
    timeout: float
    stop_event: DtmfEvent


@dataclass(kw_only=True, slots=True)
class UpdateAgentArgs:
    """The agent a host `Agent` describes (`AgentActivity._frame_kwargs`), as `update_agent` and
    `run_voice_task` install it. Each provider is three-state: absent keeps the leg, `None` removes
    it, an object replaces it. `realtime` is the realtime model the agent runs on, on a session
    opened on one; `None` on a pipeline session. `chat_ctx` replaces when present. The tools are
    one toolset, replaced together because the runner is per-agent. `turn_handling` is the agent
    layer.
    `llm_node`, `tts_node` and `stt_node` are the agent's overrides, each over the leg given beside
    it: a leg kept from the previous agent keeps that agent's node. `transcription_node`
    replaces the previous agent's.
    """

    instructions: str
    dynamic_instructions: _DynamicInstructions | None = None
    agent: str
    """The new agent's id."""
    agent_host: object | None = None
    """The new agent's `Agent`, handed back by the events that name it."""
    tools: list[ToolSpec] | None = None
    tools_host: object | None = None
    voice_agent: VoiceAgent
    """The agent as its tools are hosted: its definition (retry budgets) and its callbacks."""
    chat_ctx: list[ChatItem] | None = None
    llm: NotGivenOr[LLM | None] = NOT_GIVEN
    realtime: RealtimeLeg | None = None
    tts: NotGivenOr[TTS | None] = NOT_GIVEN
    stt: NotGivenOr[STT | None] = NOT_GIVEN
    vad: NotGivenOr[VAD | None] = NOT_GIVEN
    turn_handling: TurnHandlingOptions | None = None
    min_consecutive_speech_delay: float | None = None
    """The agent's `min_consecutive_speech_delay` in seconds; `None` defers to the session's."""
    expressive: NotGivenOr[bool | ExpressiveOptions | None] = NOT_GIVEN
    """The agent's `expressive`; `NOT_GIVEN` defers to the session's."""
    llm_node: AgentNodes | None = None
    tts_node: AgentNodes | None = None
    stt_node: AgentNodes | None = None
    transcription_node: AgentNodes | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class ReasoningOptions:
    """The reasoning effort of the session's model requests, chosen per request before any
    `llm_node` runs and handed to it as `ModelSettings.reasoning_effort`.
    """

    default: str | None = None
    """The effort of a request not covered below; `None` keeps the model's own."""
    after_delegation: str | None = None
    """The effort of a request whose last history item is the output of a delegation tool (a
    `RemoteAgent`'s or an agent's `as_tool()`); `None` uses `default`.
    """


@dataclass(kw_only=True, slots=True)
class VoiceSessionArgs:
    """What `_core.VoiceSession` is assembled from: the session's legs, hooks, nodes and options as
    `VoiceSession(...)` and `start()` hand them over.
    """

    instructions: str | None = None
    dynamic_instructions: _DynamicInstructions | None = None
    agent: str = ""
    agent_host: object | None = None
    chat_ctx: list[ChatItem] | None = None
    storage: _core_VoiceStore | None = None
    session_sink: _core_SessionBinding | None = None
    """The bound conversation view; execution resources never enter its snapshot."""
    delegation: DelegationOptions | None = None
    """Conversation-wide policy, independent of the current agent's model and tools."""
    reasoning: ReasoningOptions | None = None
    """The reasoning effort of each model request."""
    stt: STT | None = None
    vad: VAD | None = None
    llm: LLM | None = None
    realtime: RealtimeLeg | None = None
    realtime_tools: object | None = None
    """The host callable answering the current agent's tools, which a host realtime provider's
    session offers.
    """
    tts: TTS | None = None
    on_event: VoiceSession | None = None
    """Receives each session event, on the calling loop."""
    hooks: _AgentHooks | None = None
    agent_turn_handling: TurnHandlingOptions | None = None
    """The first agent's own `turn_handling` and `min_consecutive_speech_delay` in seconds: the
    agent layer of the stack.
    """
    agent_min_consecutive_speech_delay: float | None = None
    turn_detector: TurnDetectorStream | None = None
    """The turn detector over the user's audio (`turn_detection`)."""
    interruption_detector: AdaptiveInterruptionDetector | None = None
    """The adaptive-interruption detector: an object means the host's gate said yes."""
    room_io_config: RoomIoConfig
    """`RoomOptions._to_core()`, resolved per leg."""
    session_toolsets: list[Toolset] | None = None
    """Session roots are acquired before the first agent's roots and remain until shutdown."""
    tools: list[FunctionToolInfo] | None = None
    """Every tool of the first agent and the session, after native resource acquisition."""
    tools_host: object | None = None
    voice_agent: VoiceAgent | None = None
    """The first agent as its tools are hosted: its definition and its `AgentCallbacks`."""
    transcription_node: AgentNodes | None = None
    llm_node: AgentNodes | None = None
    tts_node: AgentNodes | None = None
    stt_node: AgentNodes | None = None
    host_audio_input: AudioInput | RoomAudioInput | None = None
    """The host's own io legs, replacing the room's."""
    host_audio_output: AudioOutput | DataStreamAudioOutput | None = None
    host_video_input: VideoInput | RoomVideoInput | None = None
    video_sampler: VoiceActivityVideoSampler | None = None
    """How often camera frames reach the model; `None`: every frame."""
    host_video_sampler: bool = False
    """A custom `video_sampler` callable: the host pumps and gates; the session reads no camera."""
    host_transcription_output: TranscriptionOutput | None = None
    using_default_vad: bool = False
    hook_bound: float | None = None
    """The end-of-turn hook's bound, in seconds; `None` is no hook and no wait."""
    max_unrecoverable_errors: int = 3
    stt_context: STTContextOptions | None = None
    keyterm_llm: LLM | None = None
    keyterm_tools: object | None = None
    agent_expressive: NotGivenOr[bool | ExpressiveOptions | None] = NOT_GIVEN
    """The first agent's own `expressive`; `NOT_GIVEN` defers to the session's."""
    session_id: str | None = None
    """Prefixes the ids the session mints for chat items; `None` mints a random one."""
    id_seed: int | None = None
    """What the session's ids (speeches, chat items) are drawn from; `None` draws a random one."""
    remote_session: RemoteSessionAccess | None = None
    """Serve the remote session protocol (`lk agent simulate`, the dashboard, `lk agent
    console`) on the room's byte streams, or on `console`.
    """
    console: ConsoleIo | None = None
    """`lk agent console`'s socket: the session's audio input and output, and the remote
    session's transport.
    """
    job: JobContext | None = None
    """The job whose room this is: `start()` connects it beside the opening."""
    job_run: JobRun | None = None
    """The job's run, when this is the job's primary session: the job ends once it closes."""


FillerSource: TypeAlias = str | Callable[[int], SpeechHandle | str | None] | None
"""What a filler says at each fire: its text, or the host's callable asked with the step count
(text, a handle it spoke itself, or `None` to skip the fire); `None`, every fire declined.
"""


VoiceTaskValue: TypeAlias = object | str


ReasoningOptions.__annotations__ = get_annotations(ReasoningOptions, eval_str=True)
ReasoningOptions.__module__ = "livekit.agents"
