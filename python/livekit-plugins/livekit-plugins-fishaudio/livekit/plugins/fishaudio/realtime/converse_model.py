from __future__ import annotations

import asyncio
import functools
import os
import re
import time
import weakref
from collections import deque
from collections.abc import AsyncIterable, Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any, Literal, NotRequired, TypedDict, TypeGuard, cast

import msgpack
import numpy as np

from livekit import rtc
from livekit.agents import APIConnectOptions, APIError, TokenUsage, llm, utils
from livekit.agents.llm import realtime as llm_realtime
from livekit.agents.llm.utils import remove_instructions
from livekit.agents.metrics import Metadata, RealtimeModelMetrics
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from ..log import logger
from ..models import ConverseLanguages
from ..tts import DEFAULT_BASE_URL, USER_AGENT

OwnSpeech = Literal["natural", "quiet"]

SAMPLE_RATE = 24000
NUM_CHANNELS = 1

_DUPLEX_PATH = "/v1/duplex/converse"
# Caller audio is the session clock: Fish expects a frame every 20 ms, silence included.
_FRAME_MS = 20
_FRAME_BYTES = SAMPLE_RATE * 2 * _FRAME_MS // 1000
# Old caller audio is worse than dropped caller audio: Fish Audio hears the caller this late.
_MAX_INPUT_BUFFER_MS = 300
_MAX_INPUT_BUFFER_BYTES = SAMPLE_RATE * 2 * _MAX_INPUT_BUFFER_MS // 1000
# The same limit for audio waiting on a slow connection, so it cannot pile up behind a write. One
# frame of it is kept free for the write in progress: the framework reports a frame as sent when
# it takes it, before it is written.
_MAX_UNSENT_AUDIO_FRAMES = _MAX_INPUT_BUFFER_MS // _FRAME_MS - 1
# Caller audio that arrived late leaves the audio after it waiting. When this much has been
# waiting at every tick of a window, one more frame is sent to catch up.
_INPUT_CUSHION_BYTES = 2 * _FRAME_BYTES
_INPUT_CATCH_UP_TICKS = 10
# Fish Audio reads caller audio at the pace of speech, so no extra frame is sent once the audio
# sent runs ahead of the clock by this much: what is further ahead for good is delay for good.
_MAX_INPUT_AHEAD = 0.3
# Fish streams speech at playback pace in bursts, so playout starts behind this much silence.
_CUSHION_SAMPLES = SAMPLE_RATE * 200 // 1000
# Sound the voice makes between replies ends after this much silence.
_AMBIENT_SILENCE_MS = 300
# A pause inside a reply is played up to this long; a longer one, and the silence after the
# last word, would only hold the playout back.
_MAX_PAUSE_MS = 300
# The voice's own sound stays muted for a tool call at most this long.
_AMBIENT_MUTE_TIMEOUT = 5.0
# The framework plays a frame this much later than it was given, at most: speech that starts
# within it is still over the agent's.
_PLAYOUT_SLACK = 0.1
# The framework answers a speech start with an interrupt within this long.
_SPEECH_ECHO_WINDOW = 1.0
# The framework takes a reply's words and a speech start on different ways: the last words get
# this much of a lead, or now and then they come too late for its record of a cut reply.
_LAST_WORDS_LEAD = 0.02
# Fish Audio says twice what the caller heard of a reply they cut: at once, and when the audio
# has settled. The framework records the words it has when it stops the audio and takes no
# others later, so the stop waits this long for the settled ones, and no longer.
_CUT_SETTLE = 0.06
# The framework hands a call to another agent in steps, each its own call: instructions,
# context if it is replaced, tools. They come within a few milliseconds of each other; new
# instructions that nothing follows are taken for the whole change after this long.
_AGENT_CHANGE_WAIT = 0.2
# Sound that has to make way for a tool call fades out over this long.
_FADE_OUT_MS = 30
# A reply the caller cut can be picked up again this long after it stopped.
_CUT_RESUME_WINDOW = 6.0
# Fish commits or drops the caller's words about a second after they stop.
_CALLER_COMMIT_WAIT = 1.5
_ASIDE_POLL_INTERVAL = 0.1
_DEFAULT_MAX_TEXT_BYTES = 4096
_HAS_WORDS = re.compile(r"\w")


# The session's clocks. The wall clock dates turns and replies; the event loop's clock paces the
# caller's audio, one frame every 20 ms. Tests replace them to run without waiting.


def _now() -> float:
    return time.time()


def _ticks() -> float:
    return asyncio.get_running_loop().time()


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


# The Duplex API speaks msgpack. Each event declares only the fields the session reads, and reads
# them leniently: Fish Audio adds fields and events.


class _AudioEvent(TypedDict):
    type: Literal["audio"]
    data: bytes


class _TextRules(TypedDict, total=False):
    numbers: str | None
    ack_in_t: bool | None
    avoid: list[str] | None


class _Limits(TypedDict, total=False):
    max_text_bytes: int | None


class _SessionStarted(TypedDict):
    type: Literal["session.started"]
    session_id: NotRequired[str | None]
    text_rules: NotRequired[_TextRules | None]
    limits: NotRequired[_Limits | None]


class _TurnEvent(TypedDict):
    type: Literal[
        "turn.speech_started",
        "turn.speech_ended",
        "turn.interim",
        "turn.eager",
        "turn.resumed",
        "turn.committed",
        "turn.dropped",
        "turn.backchannel",
    ]
    turn_id: NotRequired[str | None]
    eager_id: NotRequired[str | None]
    approved_eager_id: NotRequired[str | None]
    text: NotRequired[str | None]
    kind: NotRequired[str | None]


class _ReplyEvent(TypedDict):
    type: Literal["reply.started", "reply.progress", "reply.interrupted", "reply.done"]
    reply_id: NotRequired[str | None]
    spoken_chars: NotRequired[int | None]
    heard_text: NotRequired[str | None]
    unheard_text: NotRequired[str | None]
    final: NotRequired[bool | None]
    status: NotRequired[str | None]
    by: NotRequired[str | None]
    reason: NotRequired[str | None]


class _ErrorEvent(TypedDict):
    type: Literal["error"]
    code: NotRequired[str | None]
    message: NotRequired[str | None]
    recoverable: NotRequired[bool | None]


_ServerEvent = _AudioEvent | _SessionStarted | _TurnEvent | _ReplyEvent | _ErrorEvent

_TURN_EVENTS = frozenset(
    {
        "turn.speech_started",
        "turn.speech_ended",
        "turn.interim",
        "turn.eager",
        "turn.resumed",
        "turn.committed",
        "turn.dropped",
        "turn.backchannel",
    }
)


def _is_turn_event(
    event: _SessionStarted | _TurnEvent | _ReplyEvent | _ErrorEvent,
) -> TypeGuard[_TurnEvent]:
    return event["type"] in _TURN_EVENTS


# the events the session reads; any other is skipped
_READ_EVENTS = frozenset(
    {
        "session.started",
        "turn.speech_started",
        "turn.speech_ended",
        "turn.interim",
        "turn.eager",
        "turn.resumed",
        "turn.committed",
        "turn.dropped",
        "turn.backchannel",
        "reply.started",
        "reply.progress",
        "reply.interrupted",
        "reply.done",
        "error",
    }
)


class _SessionAudio(TypedDict):
    encoding: str
    sample_rate: int
    noise_cancellation: bool


class _SessionTurns(TypedDict):
    eager: bool
    backchannel: bool
    interim: bool
    speech_started: bool


class _SessionPlayback(TypedDict):
    delay_ms: int


class _SessionBackchannel(TypedDict):
    strength: int


class _SessionVoice(TypedDict):
    reference_id: str


class _SessionStart(TypedDict):
    type: Literal["session.start"]
    audio: _SessionAudio
    turns: _SessionTurns
    own_speech: str
    playback: _SessionPlayback
    backchannel: NotRequired[_SessionBackchannel]
    voice: NotRequired[_SessionVoice]
    language: NotRequired[str]


class _AudioFrame(TypedDict):
    type: Literal["audio"]
    data: bytes


# "for" is not a Python name, so the reply frames use the functional form
_ReplyText = TypedDict(
    "_ReplyText",
    {
        "type": Literal["reply.text"],
        "reply_id": str,
        "text": str,
        "for": NotRequired[str],
        "flush": NotRequired[bool],
        "last": NotRequired[bool],
    },
)


class _ReplyCancel(TypedDict):
    type: Literal["reply.cancel"]
    reply_id: str


_ClientFrame = _SessionStart | _AudioFrame | _ReplyText | _ReplyCancel


def _pack(frame: _ClientFrame) -> bytes:
    # msgpack is untyped; packb returns the packed bytes unless autoreset is off
    packed = msgpack.packb(frame, use_bin_type=True)
    if not isinstance(packed, bytes):
        raise TypeError(f"msgpack.packb returned {type(packed).__name__}")
    return packed


@dataclass
class _RealtimeOptions:
    voice: NotGivenOr[str]
    language: NotGivenOr[ConverseLanguages | str]
    own_speech: OwnSpeech
    backchannel_strength: NotGivenOr[int]
    eager_turns: bool
    answer_asides: bool
    noise_cancellation: bool
    playback_delay_ms: int
    text_rules: bool
    base_url: str
    api_key: str
    conn_options: APIConnectOptions

    def get_ws_url(self) -> str:
        return f"{self.base_url.replace('http', 'ws', 1)}{_DUPLEX_PATH}"


@dataclass
class _Reply:
    """One ``reply_id`` on the wire, shown to the framework as one generation."""

    id: str
    message_id: str
    user_initiated: bool
    message_ch: utils.aio.Chan[llm.MessageGeneration]
    function_ch: utils.aio.Chan[llm.FunctionCall]
    text_ch: utils.aio.Chan[str]
    audio_ch: utils.aio.Chan[rtc.AudioFrame]
    created_at: float = field(default_factory=lambda: _now())
    over: bool = False
    """Nothing more comes of it than what Fish Audio still reports of it: it was stopped, or the
    agent or the conversation it was written for has changed. The rest of it is not said."""
    off_record: bool = False
    """The conversation it was written for was replaced: its words and calls are in no other."""
    eager_id: str | None = None
    """Set while the reply answers a ``turn.eager`` that Fish has not committed yet."""
    exposed: bool = False
    """The framework has the generation; before that the reply is speculative."""
    cancelled: bool = False
    sent_text: str = ""
    sent_first: bool = False
    sent_last: bool = False
    wire_stopped: bool = False
    """No more text may be sent under this ``reply_id``."""
    unsent_tail: str = ""
    """Text the LLM wrote after the wire stopped, kept in case the reply is resumed."""
    continued_by: _Reply | None = None
    """The reply that says the rest of this one after a cut. What the LLM writes from then
    on goes to it."""
    message_sent: bool = False
    started: bool = False
    done: bool = False
    closed: bool = False
    llm_done: bool = False
    pushed_chars: int = 0
    """How much of the heard text the framework has been given."""
    cut_words: str | None = None
    """Set once the caller cut the reply: what they heard of it, as far as Fish Audio has said.
    The framework gets the words when the reply ends for it."""
    spoken: deque[tuple[float, int]] = field(default_factory=deque)
    """How much of the text Fish Audio had spoken, and when the caller hears it."""
    has_audio: bool = False
    first_audio_at: float | None = None
    first_call_id: str | None = None
    """The reply's first tool call that went to the framework."""
    silence_samples: int = 0
    """Silence forwarded since the last sound."""
    held_back_samples: int = 0
    """Silence not forwarded since the last sound."""
    held_calls: list[llm.FunctionCall] = field(default_factory=list)
    """Tool calls waiting for ``turn.committed``, or written after the reply was cut; a
    speculative reply must not run tools, and a cut one only if it is picked up again."""
    llm_task: asyncio.Task[None] | None = None
    usage: TokenUsage | None = None
    fut: asyncio.Future[llm.GenerationCreatedEvent] | None = None
    ambient: bool = False
    """Sound the voice made by itself between replies; it has no text."""
    resumed: bool = False
    """The rest of a reply that was cut; it is not picked up a second time."""


@dataclass
class _Cut:
    """A reply the caller stopped, which resumes if their sound turns out not to be a turn."""

    reply: _Reply
    unheard_text: str
    expiry: asyncio.Task[None] | None = None


class ConverseModel(llm.RealtimeModel):
    def __init__(
        self,
        *,
        llm: llm.LLM | str,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[ConverseLanguages | str] = NOT_GIVEN,
        own_speech: OwnSpeech = "natural",
        backchannel_strength: NotGivenOr[int] = NOT_GIVEN,
        eager_turns: bool = True,
        answer_asides: bool = False,
        noise_cancellation: bool = True,
        playback_delay_ms: int = 300,
        text_rules: bool = True,
        api_key: NotGivenOr[str] = NOT_GIVEN,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Create a Fish Audio Converse realtime model, which runs on the Live 3 model.

        See https://docs.fish.audio/features/duplex-api for more details on the Duplex API.

        Fish Audio listens, decides when the user's turn starts and ends, and speaks. The
        ``llm`` writes the replies: the model runs it on every user turn and streams its
        text to Fish Audio, so instructions, chat context and tools work as with any LLM.

        Fish Audio handles interruptions itself. It tells a real interruption from a
        backchannel or noise, stops its own speech, and reports the text the user heard.

        Fish Audio also decides when the user's turn ends, and that cannot be turned off:
        push-to-talk and other manual turn-taking are not supported, and ending or cancelling
        a turn from ``session.start_user_turn()`` has no effect on it.

        Args:
            llm (llm.LLM | str): The LLM that writes the replies. A string names a LiveKit
                Inference model, such as ``"google/gemma-4-31b-it"``.
            voice (NotGivenOr[str]): Fish Audio voice model ID. Uses Fish Audio's default
                voice if unset.
            language (NotGivenOr[ConverseLanguages | str]): The language the agent speaks,
                such as ``"en"`` or ``"de"``, so the ``llm`` has to write its replies in it
                too. The user is transcribed in whatever language they speak. Uses Fish
                Audio's default, English, if unset.
            own_speech (OwnSpeech): ``"natural"`` lets the voice add its own backchannels
                and breaths between replies; ``"quiet"`` turns them off. Defaults to
                ``"natural"``.
            backchannel_strength (NotGivenOr[int]): How readily the voice backchannels,
                from 1 to 10. Lower values make it backchannel less often. Uses Fish
                Audio's default if unset.
            eager_turns (bool): Start the LLM as soon as the user pauses, before Fish Audio
                confirms the turn has ended. Tool calls still wait for the confirmation.
                Defaults to True.
            answer_asides (bool): Fish Audio marks speech it judges was not meant for the
                agent as an aside, and never lets it interrupt. With this on, an aside said
                over a reply is still answered once the reply has ended, for a user who
                talked over the agent. Leave it off where the agent can hear itself, such
                as on a speakerphone. Defaults to False.
            noise_cancellation (bool): Denoise the user's audio before Fish Audio listens
                to it. Defaults to True.
            playback_delay_ms (int): Delay between Fish Audio sending audio and the user
                hearing it, in milliseconds, from 0 to 2000. Fish Audio uses it to work out
                what the user heard before an interruption. Defaults to 300.
            text_rules (bool): Append Fish Audio's rules for writing spoken text to the
                instructions. Defaults to True.
            api_key (NotGivenOr[str]): Fish Audio API key. Reads ``FISH_API_KEY`` if unset.
            base_url (NotGivenOr[str]): Custom base URL. Defaults to ``https://api.fish.audio``.
            conn_options (APIConnectOptions): Retry and timeout settings for the connection.
        """
        super().__init__(
            capabilities=_capabilities(),
        )

        fish_api_key = api_key if is_given(api_key) else os.getenv("FISH_API_KEY")
        if not fish_api_key:
            raise ValueError(
                "Fish Audio API key is required, either as argument or set "
                "FISH_API_KEY environment variable"
            )

        if is_given(backchannel_strength) and not 1 <= backchannel_strength <= 10:
            raise ValueError("backchannel_strength must be an integer from 1 to 10")
        if not 0 <= playback_delay_ms <= 2000:
            raise ValueError("playback_delay_ms must be an integer from 0 to 2000")

        self._owns_llm = isinstance(llm, str)
        self._llm = _resolve_llm(llm)
        self._opts = _RealtimeOptions(
            voice=voice,
            language=language,
            own_speech=own_speech,
            backchannel_strength=backchannel_strength,
            eager_turns=eager_turns,
            answer_asides=answer_asides,
            noise_cancellation=noise_cancellation,
            playback_delay_ms=playback_delay_ms,
            text_rules=text_rules,
            base_url=base_url if is_given(base_url) else DEFAULT_BASE_URL,
            api_key=fish_api_key,
            conn_options=conn_options,
        )
        self._sessions = weakref.WeakSet[ConverseSession]()

    @property
    def model(self) -> str:
        return "live-3"

    @property
    def provider(self) -> str:
        return "fishaudio"

    def session(self, *, turn_detection_disabled: bool = False) -> ConverseSession:
        # turn detection is what the Duplex API is; it cannot be turned off
        session = ConverseSession(self)
        self._sessions.add(session)
        return session

    async def aclose(self) -> None:
        try:
            await asyncio.gather(*(session.aclose() for session in list(self._sessions)))
        finally:
            if self._owns_llm:
                await self._llm.aclose()


def _capabilities() -> llm.RealtimeCapabilities:
    return llm.RealtimeCapabilities(
        # Fish Audio reports the heard text itself
        message_truncation=False,
        turn_detection=True,
        user_transcription=True,
        # the framework asks for the reply to a tool result, so its step limit applies
        auto_tool_reply_generation=False,
        audio_output=True,
        manual_function_calls=True,
        # Fish Audio decides what interrupts the agent
        supports_overlapping_speech=True,
        mutable_chat_context=True,
        mutable_instructions=True,
        mutable_tools=True,
        per_response_tool_choice=True,
        supports_say=True,
        # the session answers each turn Fish Audio commits by itself
        auto_turn_reply_generation=True,
    )


def _resolve_llm(model: llm.LLM | str) -> llm.LLM:
    if not isinstance(model, str):
        return model

    # imported lazily: inference pulls in every hosted model type
    from livekit.agents import inference

    return inference.LLM(model)


class ConverseSession(llm.RealtimeWebSocketSession[_ServerEvent, bytes]):
    """A conversation on the Duplex API. The framework runs the socket; each connection opens
    with ``session.start``, and nothing else goes until Fish Audio answers ``session.started``."""

    awaits_ready = True

    def __init__(self, realtime_model: ConverseModel) -> None:
        super().__init__(
            realtime_model,
            conn_options=realtime_model._opts.conn_options,
            input_sample_rate=SAMPLE_RATE,
            input_num_channels=NUM_CHANNELS,
        )
        self._realtime_model: ConverseModel = realtime_model
        self._opts = realtime_model._opts
        self._llm = realtime_model._llm

        self._tools = llm.ToolContext.empty()
        self._tool_choice: llm.ToolChoice | None = None
        self._instructions: str | None = None
        self._chat_ctx = llm.ChatContext.empty()

        # set while Fish Audio's session is started
        self._ready = asyncio.Event()
        # whether the last connection got as far as session.started
        self._was_connected = False
        self._reconnecting = False
        self._connect_started_at = 0.0
        # the connection could not be restored; nothing more can be said
        self._failed = False
        self._closing = False
        self._session_id: str | None = None
        self._text_rules: _TextRules = {}
        self._max_text_bytes = _DEFAULT_MAX_TEXT_BYTES
        # reply frames written before session.started
        self._pending_frames: list[_ReplyText | _ReplyCancel] = []
        # why Fish Audio is about to close the connection
        self._last_error = ""

        self._input_buf = bytearray()
        # the least caller audio left waiting after a tick, over the ticks counted so far
        self._input_floor_bytes = _MAX_INPUT_BUFFER_BYTES
        self._input_floor_ticks = 0
        # the time on the loop's clock that the audio sent to this session reaches
        self._input_sent_until = _ticks()
        # the audio frames handed to the connection that it has not taken yet
        self._unsent_audio: set[int] = set()

        self._replies: dict[str, _Reply] = {}
        self._speculative: _Reply | None = None
        self._ambient: _Reply | None = None
        self._ambient_silence_ms = 0.0
        # a tool call is waiting for the floor since then, so the voice's own sound is not played
        self._ambient_muted_at: float | None = None
        # Fish Audio's last audio was sound, played or not, so more sound now is the rest of it
        self._in_sound = False

        self._conn_tag = utils.shortuuid("")
        self._turn_started_at: dict[str, float] = {}
        self._cut: _Cut | None = None
        self._held_asides: list[tuple[str, float]] = []
        self._last_backchannel = ""
        self._caller_heard_at: float | None = None
        self._caller_speaking = False
        # the framework was told that the caller is speaking
        self._speech_reported = False
        # the caller spoke, or made a sound, over the agent, and the framework was not told
        self._speech_held_back = False
        # replies the caller cut whose settled words Fish Audio has not sent yet
        self._cutting: list[_Reply] = []
        # carries a caller's cut to the framework: the words first, then the cut
        self._cut_report: asyncio.Task[None] | None = None
        # the framework has not answered the last speech start with an interrupt yet: until
        # when that is waited for
        self._speech_echo_until = 0.0
        # set while the agent is changing, from its new instructions to its new tools
        self._agent_change: asyncio.Task[None] | None = None
        # the turns that wait came during a change that nothing completed
        self._change_in_doubt = False
        # what waits until the session is settled (see _in_order)
        self._waiting: deque[Callable[[], None]] = deque()
        # when what the framework was given to play has been played
        self._playout_until = 0.0
        self._aside_task: asyncio.Task[None] | None = None
        self._tasks = utils.aio.TaskSet()
        self._closers = utils.aio.TaskSet()
        self._close_atask: asyncio.Task[None] | None = None

        self._pump_atask = self._tasks.spawn(self._pump_task(), name="fishaudio-converse-pump")
        self._pump_atask.add_done_callback(self._on_pump_done)

    # -- ConverseSession ---------------------------------------------------------------

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx.copy()

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    @property
    def session_id(self) -> str | None:
        """Fish Audio's ID for the current connection, for support requests."""
        return self._session_id

    async def update_instructions(self, instructions: str) -> None:
        """Sets the instructions, which may be the first step of a handoff: a caller's turn that
        ends now waits for the tools or for a reply request. If neither comes, the turn is kept
        in the conversation, and an ``error`` event says that it was not answered."""
        self._instructions = instructions
        # what was written with the old instructions is not said any more: a reply for an
        # uncommitted turn, and the rest of one that was cut
        self._cancel_speculative()
        self._end_replies()
        # a handoff goes on with the context and the tools, each in a call of its own
        self._begin_agent_change()

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        """Makes ``chat_ctx`` the conversation. It is the whole of it: what it leaves out is gone,
        however recent, answered or not. The framework adds single items to the session's own
        context, which leaves nothing out."""
        incoming = chat_ctx.copy(
            exclude_empty_message=True,
            exclude_handoff=True,
            exclude_config_update=True,
        )
        # the instructions arrive through update_instructions; other system messages stay
        remove_instructions(incoming)
        # the result of a call the conversation does not have answers nothing
        calls = {item.call_id for item in incoming.items if item.type == "function_call"}
        incoming.items = [
            item
            for item in incoming.items
            if item.type != "function_call_output" or item.call_id in calls
        ]

        # a reply being written for an uncommitted turn used the old context
        self._cancel_speculative()

        kept = {item.id for item in incoming.items}
        replaced = any(item.id not in kept for item in self._chat_ctx.items)
        self._chat_ctx = incoming
        if replaced:
            self._end_replies()
            self._held_asides = []
            for reply in list(self._replies.values()):
                if not reply.exposed or reply.ambient:
                    # not written yet, or it has no words
                    continue
                # what is being said may end, and nothing of it is in the new conversation
                reply.off_record = True
                if self._agent_change is not None and not reply.started:
                    # not heard yet, and the agent it was written for has left
                    self._cancel_reply(reply)
        if self._agent_change is not None:
            # a step of a handoff: the tools are still to come
            self._begin_agent_change()

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        self._tools = llm.ToolContext(tools)
        self._cancel_speculative()
        # the last step of a handoff
        self._end_agent_change()

    def update_options(self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN) -> None:
        if is_given(tool_choice):
            self._tool_choice = tool_choice

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        # the caller's audio is not sent as it comes: it waits here for the session's own
        # 20 ms clock (see _pump_task), which Fish Audio needs even while the caller is silent
        if self._closing:
            return

        self._input_buf.extend(frame.data.cast("B"))

        overflow = len(self._input_buf) - _MAX_INPUT_BUFFER_BYTES
        if overflow > 0:
            del self._input_buf[:overflow]

    def push_video(self, frame: rtc.VideoFrame) -> None:
        pass

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        fut: asyncio.Future[llm.GenerationCreatedEvent] = asyncio.Future()
        if self._closing or self._failed:
            fut.set_exception(llm.RealtimeError("the session is closed"))
            return fut

        reply = self._new_reply(user_initiated=True)
        reply.fut = fut

        def _begin() -> None:
            if fut.cancelled():
                self._cancel_reply(reply)
            if reply.closed:
                return
            self._expose(reply)
            self._start_llm(
                reply,
                instructions=instructions if is_given(instructions) else None,
                tool_choice=tool_choice,
                tools=tools,
            )

        self._begin_asked_for(_begin)
        return fut

    def say(self, text: str | AsyncIterable[str]) -> asyncio.Future[llm.GenerationCreatedEvent]:
        fut: asyncio.Future[llm.GenerationCreatedEvent] = asyncio.Future()
        if self._closing or self._failed:
            fut.set_exception(llm.RealtimeError("the session is closed"))
            return fut

        reply = self._new_reply(user_initiated=True)
        reply.fut = fut

        def _begin() -> None:
            if fut.cancelled():
                self._cancel_reply(reply)
            if reply.closed:
                return
            self._expose(reply)
            reply.llm_task = self._create_task(self._say_task(reply, text))

        self._begin_asked_for(_begin)
        return fut

    def _begin_asked_for(self, begin: Callable[[], None]) -> None:
        # the framework's updates and requests reach the session in order: with a request, the
        # updates of a handoff are over
        self._end_agent_change()
        self._in_order(begin)

    def commit_audio(self) -> None:
        # caller audio is consumed continuously, there is no buffer to commit
        logger.warning(
            "Fish Audio decides when the user's turn ends, ending it by hand has no effect"
        )

    def clear_audio(self) -> None:
        # only audio not sent yet: Fish Audio has no way to discard a turn it is hearing
        self._input_buf.clear()

    def _core_send(self, cmd: Any) -> None:
        # the framework names the reply it stops, which interrupt() cannot say. It interrupts
        # after each speech start too, and by then the reply to that speech can be on its way
        if type(cmd).__name__ != "Interrupt":
            super()._core_send(cmd)
            return
        # its answer to a speech start stops what it names and no more: whether the reply the
        # caller cut goes on is Fish Audio's to say. Any other interrupt is meant, and is the
        # same command
        if _now() >= self._speech_echo_until:
            self._end_replies()
        self._speech_echo_until = 0.0
        # without a name it knows of no reply in progress
        reply = self._replies.get(cmd.response_id or "")
        if reply is not None and not reply.closed:
            self._cancel_reply(reply)

    def interrupt(self) -> None:
        # a speculative reply is not the framework's to stop: it has not been told of it
        for reply in list(self._replies.values()):
            if reply.exposed and not reply.done and not reply.ambient:
                self._cancel_reply(reply)
        self._end_replies()

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        pass  # Fish Audio reports the heard text, and only that is kept

    async def aclose(self) -> None:
        # shielded: whoever stops waiting for the close does not stop the close
        await asyncio.shield(self._start_close())

    def _start_close(self) -> asyncio.Task[None]:
        """Ends the session at once and lets go of its connection; one close, however often and
        by whomever it is asked for."""
        if self._close_atask is None:
            # from here on nothing comes in (decode, on_message) and nothing new starts
            self._closing = True
            self._ready.clear()
            self._pump_atask.cancel()
            self._reset_replies("the session closed")
            self._close_atask = self._closers.spawn(self._close(), name="fishaudio-converse-close")
        return self._close_atask

    async def _close(self) -> None:
        try:
            await super().aclose()
        finally:
            try:
                await self._tasks.aclose()
            finally:
                # the connection is quiet and no task is left: whatever the framework was
                # given ends here, also when the connection's own close failed
                self._reset_replies("the session closed")

    # -- one thing after another -------------------------------------------------------

    def _settled(self) -> bool:
        """Whether a reply may start. Not while the agent is changing: a reply written then
        could have one agent's instructions and another's conversation or tools. And not while
        a caller's cut is on its way to the framework, which stops every reply it knows of
        when the cut arrives."""
        return self._agent_change is None and self._cut_report is None

    def _in_order(self, step: Callable[[], None]) -> None:
        """Takes ``step`` now if the session is settled, or once it is, after what waits
        already. Fish Audio's turn events and every start of a reply come through here, so
        they keep their order."""
        if self._closing:
            return
        if self._settled() and not self._waiting:
            step()
        else:
            self._waiting.append(step)

    def _go_on(self) -> None:
        """Takes what waited, for as long as the session stays settled."""
        while self._waiting and self._settled() and not self._closing:
            step = self._waiting.popleft()
            try:
                step()
            except Exception as e:
                # one event failed; the ones behind it are still read
                self._emit_error(e, recoverable=True)
        if not self._waiting:
            self._change_in_doubt = False

    def _begin_agent_change(self) -> None:
        if self._closing:
            return
        if self._agent_change is not None:
            self._agent_change.cancel()
        self._agent_change = self._create_task(
            self._agent_change_task(), name="fishaudio-converse-agent"
        )

    async def _agent_change_task(self) -> None:
        await _sleep(_AGENT_CHANGE_WAIT)
        # nothing says that new instructions came alone, or that the rest of a handoff is
        # late. A turn that waited for it gets no answer made of one agent's instructions and
        # another's context or tools (see _on_turn_committed)
        self._agent_change = None
        self._change_in_doubt = True
        self._go_on()

    def _end_agent_change(self) -> None:
        if self._agent_change is None:
            return
        self._agent_change.cancel()
        self._agent_change = None
        self._go_on()

    # -- connection --------------------------------------------------------------------

    async def connect(self, conn_options: APIConnectOptions) -> llm_realtime.WebSocketTarget:
        # a connection the framework replaced without an error is lost all the same
        self._connection_lost()
        self._connect_started_at = time.perf_counter()
        self._conn_tag = utils.shortuuid("")
        self._last_error = ""
        # a new connection is a new stream
        self._in_sound = False
        # what was handed to the last connection went with it
        self._unsent_audio.clear()
        return llm_realtime.WebSocketTarget(
            self._opts.get_ws_url(),
            headers={
                "Authorization": f"Bearer {self._opts.api_key}",
                "User-Agent": USER_AGENT,
            },
        )

    def setup(self) -> bytes:
        return _pack(self._session_start_frame())

    def encode(self, item: rtc.AudioFrame) -> bytes | None:
        # nothing reaches the socket as input: caller audio goes out on the session's own
        # clock, through send_now (see push_audio and _pump_task)
        return None

    def decode(self, frame: bytes | str) -> _ServerEvent | None:
        if self._closing:
            # the session is over for the application: what the connection still delivers
            # is not read
            return None
        if isinstance(frame, str):
            # the Duplex API speaks binary frames: a text one (one it added since) is not read
            llm_realtime.log_skipped("Fish Audio", "a text frame")
            return None
        try:
            value = msgpack.unpackb(frame, raw=False)
        except ValueError as e:
            raise llm_realtime.protocol_error(self, f"a frame that is not msgpack: {e}") from e
        if not isinstance(value, dict):
            llm_realtime.log_skipped("Fish Audio", f"a msgpack {type(value).__name__}")
            return None

        event_type = value.get("type")
        if event_type == "audio":
            data = value.get("data")
            if not isinstance(data, bytes):
                raise llm_realtime.protocol_error(self, "an audio event without audio")
            return _AudioEvent(type="audio", data=data)

        self.emit("fishaudio_server_event_received", value)
        if event_type not in _READ_EVENTS:
            # an event the session does not read (one Fish Audio added since): named once
            llm_realtime.log_skipped("Fish Audio", str(event_type))
            return None
        # read leniently, field by field, where each is used: Fish Audio adds fields
        return cast(_ServerEvent, value)

    def on_message(self, message: _ServerEvent) -> None:
        if self._closing:
            return
        if message["type"] == "audio":
            self._on_audio(message["data"])
        else:
            self._handle_event(message)

    def sent_now(self, message: bytes) -> None:
        self._unsent_audio.discard(id(message))

    def _emit_socket_error(self, error: Exception, *, recoverable: bool) -> None:
        if self._last_error and isinstance(error, APIError) and error.detail is None:
            # Fish Audio said why before it closed the session
            error.detail = self._last_error
        self._last_error = ""
        # replies in flight died with the connection; the conversation itself is ours, so
        # the next connection carries on from it
        self._connection_lost()
        super()._emit_socket_error(error, recoverable=recoverable)
        if not recoverable:
            self._failed = True
            self._pump_atask.cancel()
            self._reset_replies("the connection to Fish Audio failed")

    def _connection_lost(self) -> None:
        self._ready.clear()
        if not self._was_connected:
            return
        self._was_connected = False
        self._reconnecting = True
        self._reset_replies("the connection to Fish Audio was lost")

    async def _pump_task(self) -> None:
        next_at = _ticks()
        while True:
            # while the connection is not taking writes the audio stays in the input
            # buffer, which keeps only the newest of it
            room = _MAX_UNSENT_AUDIO_FRAMES - len(self._unsent_audio)
            if self._ready.is_set() and room > 0:
                for chunk in self._take_caller_audio(room=room):
                    packed = _pack(_AudioFrame(type="audio", data=chunk))
                    self._unsent_audio.add(id(packed))
                    self.send_now(packed)

            next_at += _FRAME_MS / 1000
            delay = next_at - _ticks()
            if delay < -0.1:
                # fell behind (a blocked loop): the missed frames are not sent late
                next_at = _ticks()
                delay = 0
            await _sleep(max(delay, 0))

    def _on_pump_done(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if isinstance(error, Exception):
            # without the pump Fish Audio hears nothing more: the session is over
            self._failed = True
            self._emit_error(error, recoverable=False)
            self._start_close()

    def _session_start_frame(self) -> _SessionStart:
        frame = _SessionStart(
            type="session.start",
            audio=_SessionAudio(
                encoding="pcm_s16le",
                sample_rate=SAMPLE_RATE,
                noise_cancellation=self._opts.noise_cancellation,
            ),
            turns=_SessionTurns(
                eager=self._opts.eager_turns,
                backchannel=True,
                interim=True,
                speech_started=True,
            ),
            own_speech=self._opts.own_speech,
            playback=_SessionPlayback(delay_ms=self._opts.playback_delay_ms),
        )
        if is_given(self._opts.backchannel_strength):
            frame["backchannel"] = _SessionBackchannel(strength=self._opts.backchannel_strength)
        if is_given(self._opts.voice):
            frame["voice"] = _SessionVoice(reference_id=self._opts.voice)
        if is_given(self._opts.language):
            frame["language"] = self._opts.language
        return frame

    def _take_caller_audio(self, *, room: int = _MAX_UNSENT_AUDIO_FRAMES) -> list[bytes]:
        """The caller audio to send on one 20 ms tick, ``room`` frames at most."""
        now = _ticks()
        # ticks were missed while the connection took no writes or the event loop was busy:
        # audio older than the input buffer keeps is lost, so that time is not made up for
        self._input_sent_until = max(self._input_sent_until, now - _MAX_INPUT_BUFFER_MS / 1000)
        frames = self._next_caller_frames(ahead=self._input_sent_until - now, room=room)
        self._input_sent_until += len(frames) * _FRAME_MS / 1000
        return frames

    def _next_caller_frames(self, *, ahead: float, room: int) -> list[bytes]:
        if len(self._input_buf) < _FRAME_BYTES:
            self._input_floor_bytes = _MAX_INPUT_BUFFER_BYTES
            self._input_floor_ticks = 0
            if ahead >= _FRAME_MS / 1000 / 2:
                # the audio sent already covers this tick
                return []
            # the caller's audio is late: silence keeps the session clock, and the audio
            # that comes next is sent one frame behind
            return [bytes(_FRAME_BYTES)]

        frames = [self._take_caller_frame()]
        self._input_floor_bytes = min(self._input_floor_bytes, len(self._input_buf))
        self._input_floor_ticks += 1
        if self._input_floor_ticks < _INPUT_CATCH_UP_TICKS:
            return frames

        ahead_with_extra = ahead + 2 * _FRAME_MS / 1000
        late = self._input_floor_bytes >= _INPUT_CUSHION_BYTES
        if late and ahead_with_extra <= _MAX_INPUT_AHEAD:
            if len(frames) >= room:
                # the connection is behind as well: the extra frame goes once it has room
                return frames
            # more audio than the cushion waited through the whole window, so Fish Audio
            # is hearing the caller late: an extra frame brings it back. A caller whose clock
            # runs fast uses up the room ahead; the input buffer then drops the surplus
            frames.append(self._take_caller_frame())
        self._input_floor_bytes = _MAX_INPUT_BUFFER_BYTES
        self._input_floor_ticks = 0
        return frames

    def _take_caller_frame(self) -> bytes:
        frame = bytes(self._input_buf[:_FRAME_BYTES])
        del self._input_buf[:_FRAME_BYTES]
        return frame

    def _send(self, frame: _ReplyText | _ReplyCancel) -> None:
        if self._closing:
            return
        if not self._ready.is_set():
            self._pending_frames.append(frame)
            return
        if frame["type"] == "reply.cancel":
            self.send_now(_pack(frame))
            return
        # split here and not where it is written: the limit is this connection's
        for piece in _split_reply_text(frame, self._max_text_bytes):
            self.send_now(_pack(piece))

    def _emit_error(self, error: Exception, *, recoverable: bool) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=_now(),
                label=self._realtime_model.label,
                error=error,
                recoverable=recoverable,
            ),
        )

    # -- audio -------------------------------------------------------------------------

    def _audio_owner(self) -> _Reply | None:
        """The reply Fish Audio's output belongs to right now, if any."""
        pending: _Reply | None = None
        speaking: _Reply | None = None
        for reply in self._replies.values():
            if not reply.exposed or reply.done or reply.ambient:
                continue
            if reply.started:
                speaking = reply
            elif reply.sent_first and not reply.closed:
                pending = reply
        return speaking or pending

    def _on_audio(self, data: bytes) -> None:
        if not data:
            return

        # between replies Fish Audio sends exact zeros, so any other sample is sound
        silent = data.count(0) == len(data)
        samples = len(data) // 2
        starts_sound = not silent and not self._in_sound
        self._in_sound = not silent

        owner = self._audio_owner()
        if owner is not None:
            self._close_ambient()
            self._push_spoken_text(owner)
            if owner.closed or owner.cut_words is not None:
                # the framework stopped this reply, or the caller did; what is left of its
                # sound is not played
                return
            if not silent:
                cushion = _CUSHION_SAMPLES if starts_sound else 0
                if owner.has_audio:
                    # what was held back of the pause has eaten into the cushion: put it back
                    cushion = min(owner.held_back_samples, _CUSHION_SAMPLES)
                owner.silence_samples = 0
                owner.held_back_samples = 0
                self._forward_audio(owner, data, cushion=cushion)
                return
            # a short pause is played as it comes; the rest of a long one, and the silence
            # after the last word, would only keep the playout busy
            if owner.has_audio and owner.silence_samples < SAMPLE_RATE * _MAX_PAUSE_MS // 1000:
                owner.silence_samples += samples
                self._forward_audio(owner, data)
            else:
                owner.held_back_samples += samples
            return

        ambient = self._ambient
        if self._reply_in_flight() or self._cut_report is not None:
            # a reply is on its way and plays first; the sound would come out after it. Or
            # the caller has just taken the floor
            self._close_ambient()
            return

        if self._ambient_muted():
            # a generation plays one after another, and the tool call is behind this one
            if ambient is not None:
                if not silent:
                    self._forward_audio(ambient, _fade_out(data))
                self._close_ambient()
            return

        if silent:
            if ambient is None:
                return
            self._ambient_silence_ms += samples / SAMPLE_RATE * 1000
            if self._ambient_silence_ms >= _AMBIENT_SILENCE_MS:
                self._close_ambient()
                return
            self._forward_audio(ambient, data)
            return

        # the voice's own sound outside a reply: a backchannel, a breath
        if ambient is None:
            ambient = self._new_reply(user_initiated=False)
            ambient.ambient = True
            self._ambient = ambient
            self._expose(ambient, modalities=["audio"])
        self._ambient_silence_ms = 0.0
        starts_playout = starts_sound and not ambient.has_audio
        self._forward_audio(ambient, data, cushion=_CUSHION_SAMPLES if starts_playout else 0)

    def _forward_audio(self, reply: _Reply, data: bytes, *, cushion: int = 0) -> None:
        """Hand over audio, behind this many samples of silence."""
        if reply.audio_ch.closed:
            return

        if cushion:
            # only next to silence of Fish Audio's own: how much is still to be played is not
            # known, and silence added anywhere else could be heard inside a word
            self._play(reply, bytes(cushion * 2))
        if not reply.has_audio:
            reply.has_audio = True
            reply.first_audio_at = _now()
        self._play(reply, data)

    def _play(self, reply: _Reply, data: bytes) -> None:
        reply.audio_ch.send_nowait(_audio_frame(data))
        starts_at = max(self._playout_until, _now())
        self._playout_until = starts_at + len(data) / 2 / SAMPLE_RATE

    def _agent_heard(self) -> bool:
        """Whether the agent is being heard, or is about to be."""
        if self._reply_in_flight() or self._ambient is not None:
            return True
        # Fish Audio is done with a reply before the framework has played all of it
        return _now() < self._playout_until + _PLAYOUT_SLACK

    def _ambient_muted(self) -> bool:
        muted_at = self._ambient_muted_at
        if muted_at is None:
            return False
        if _now() - muted_at > _AMBIENT_MUTE_TIMEOUT:
            self._ambient_muted_at = None
            return False
        return True

    def _close_ambient(self) -> None:
        ambient = self._ambient
        if ambient is None:
            return
        self._ambient = None
        self._ambient_silence_ms = 0.0
        ambient.done = True
        self._close_generation(ambient)
        self._replies.pop(ambient.id, None)

    # -- server events -----------------------------------------------------------------

    def _handle_event(
        self, event: _SessionStarted | _TurnEvent | _ReplyEvent | _ErrorEvent
    ) -> None:
        if event["type"] == "session.started":
            self._on_session_started(event)
        elif event["type"] == "reply.started":
            self._on_reply_started(event)
        elif event["type"] == "reply.progress":
            self._on_reply_progress(event)
        elif event["type"] == "reply.interrupted":
            self._on_reply_interrupted(event)
        elif event["type"] == "reply.done":
            self._on_reply_done(event)
        elif event["type"] == "error":
            self._on_error(event)
        elif _is_turn_event(event):
            # the caller's turns start replies: one after another, and none while the session
            # is not settled
            self._in_order(functools.partial(self._handle_turn_event, event))
        else:
            self._skip_unknown_message(event)

    def _handle_turn_event(self, event: _TurnEvent) -> None:
        if event["type"] == "turn.speech_started":
            self._turn_started_at[str(event.get("turn_id"))] = _now()
            self._caller_heard_at = _now()
            self._ambient_muted_at = None
            self._caller_speaking = True
            # the framework takes a speech start for a barge-in and stops what is being said.
            # Any sound of the caller's starts one, and over the agent's speech Fish Audio alone
            # decides what interrupts: the framework hears of it then (_report_barge_in)
            if self._agent_heard():
                self._speech_held_back = True
            else:
                self._report_speech_started()
        elif event["type"] == "turn.speech_ended":
            self._caller_speaking = False
            self._report_speech_stopped()
        elif event["type"] == "turn.interim":
            self._on_turn_interim(event)
        elif event["type"] == "turn.eager":
            self._on_turn_eager(event)
        elif event["type"] == "turn.resumed":
            self._on_turn_resumed(event)
        elif event["type"] == "turn.committed":
            self._on_turn_committed(event)
        elif event["type"] == "turn.dropped":
            self._on_turn_dropped(event)
        elif event["type"] == "turn.backchannel":
            self._last_backchannel = str(event.get("text") or "").strip()

    def _report_speech_started(self) -> None:
        self._speech_held_back = False
        self._speech_reported = True
        # the framework answers with an interrupt (see _core_send)
        self._speech_echo_until = _now() + _SPEECH_ECHO_WINDOW
        self.emit("input_speech_started", llm.InputSpeechStartedEvent())

    def _report_speech_stopped(self) -> None:
        if not self._speech_reported:
            return
        self._speech_reported = False
        self.emit(
            "input_speech_stopped", llm.InputSpeechStoppedEvent(user_transcription_enabled=True)
        )

    def _report_barge_in(self) -> None:
        """Tells the framework that the caller took the floor: it stops what it is playing and
        records the reply as cut."""
        self._playout_until = 0.0
        # each start has its stop
        self._report_speech_stopped()
        self._report_speech_started()
        if not self._caller_speaking:
            self._report_speech_stopped()

    def _on_session_started(self, event: _SessionStarted) -> None:
        self._session_id = event.get("session_id")
        self._text_rules = event.get("text_rules") or {}
        limits = event.get("limits") or {}
        self._max_text_bytes = int(limits.get("max_text_bytes") or _DEFAULT_MAX_TEXT_BYTES)
        if self._ready.is_set():
            return
        self._report_connection_acquired(time.perf_counter() - self._connect_started_at)
        self._ready.set()
        self._was_connected = True
        self._input_sent_until = _ticks()
        # what the caller said while there was no session is not said to this one
        self._input_buf.clear()
        if self._reconnecting:
            self._reconnecting = False
            self.emit("session_reconnected", llm.RealtimeSessionReconnectedEvent())

        pending = self._pending_frames
        self._pending_frames = []
        for frame in pending:
            self._send(frame)
        # the connection takes the caller's audio and the replies from here on
        self.report(llm_realtime.Ready())

    def _on_error(self, event: _ErrorEvent) -> None:
        code = str(event.get("code"))
        detail = f"{code}: {event.get('message')}"
        if event.get("recoverable"):
            logger.warning("Fish Audio reported an error", extra={"code": code})
            error = APIError(
                "Fish Audio reported an error",
                kind="server",
                body={"code": code},
                detail=detail,
            )
            self._emit_error(error, recoverable=True)
            return
        # the server closes the session next, and the close is what gets reported, with this
        # as its detail (see _emit_socket_error)
        self._last_error = detail
        logger.warning("Fish Audio is ending the session", extra={"code": code})

    def _item_id(self, turn_id: str) -> str:
        return f"fish_{self._conn_tag}_{turn_id}"

    def _on_turn_interim(self, event: _TurnEvent) -> None:
        self._caller_heard_at = _now()
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=self._item_id(str(event.get("turn_id"))),
                transcript=str(event.get("text") or ""),
                is_final=False,
            ),
        )

    def _on_turn_eager(self, event: _TurnEvent) -> None:
        eager_id = str(event.get("eager_id") or "")
        text = str(event.get("text") or "").strip()
        if not eager_id or not text:
            return
        self._caller_heard_at = _now()
        if self._change_in_doubt:
            return

        self._cancel_speculative()
        reply = self._new_reply(user_initiated=False)
        reply.eager_id = eager_id
        self._speculative = reply

        user_texts: list[str] = []
        for held_text, _ in self._held_asides:
            user_texts.append(held_text)
        user_texts.append(text)
        self._start_llm(reply, user_texts=user_texts)

    def _on_turn_resumed(self, event: _TurnEvent) -> None:
        self._caller_heard_at = _now()
        speculative = self._speculative
        if speculative is not None and speculative.eager_id == event.get("eager_id"):
            self._cancel_speculative()

    def _on_turn_committed(self, event: _TurnEvent) -> None:
        turn_id = str(event.get("turn_id") or "")
        text = str(event.get("text") or "").strip()
        started_at = self._turn_started_at.pop(turn_id, None)
        self._caller_heard_at = None
        if not text:
            # nothing was said after all, as with a dropped turn
            self._speech_held_back = False
            self._cancel_speculative()
            self._resume_cut()
            return

        if event.get("kind") == "aside":
            self._speech_held_back = False
            self._on_aside(text)
            return

        # a real turn: the reply it cut is not picked up again, and a reply still being
        # written for an earlier turn would answer without it
        self._end_replies()
        barge_in = self._speech_held_back or self._agent_heard()
        for reply in list(self._replies.values()):
            if reply.exposed and not reply.done and not reply.ambient:
                self._cancel_reply(reply)
        self._close_ambient()
        if barge_in:
            # before the answer: the framework stops everything it knows of
            self._report_barge_in()
        self._take_held_asides()
        self._add_user_turn(self._item_id(turn_id), text, started_at)
        if self._change_in_doubt:
            message = (
                "a turn was not answered: it ended right after the instructions changed, and "
                "neither tools nor a reply request followed them. generate_reply() answers it"
            )
            self._emit_error(llm.RealtimeError(message), recoverable=True)
            return

        speculative = self._speculative
        approved = event.get("approved_eager_id")
        if speculative is not None and approved and speculative.eager_id == approved:
            self._speculative = None
            self._expose(speculative)
            return

        self._cancel_speculative()
        self._answer()

    def _on_aside(self, text: str) -> None:
        # speech not meant for the agent stops nothing and gets no reply of its own
        over_reply = self._reply_in_flight()
        self._cancel_speculative()

        # Fish Audio already called an "mm-hmm" a backchannel; it asks for nothing
        backchannel = text == self._last_backchannel
        self._last_backchannel = ""

        answerable = self._opts.answer_asides and _HAS_WORDS.search(text) and not backchannel
        if (over_reply or self._held_asides) and answerable:
            # said over a reply, it may be the user talking over the agent without Fish
            # Audio taking it for a turn: the LLM gets the words once the reply has ended
            self._held_asides.append((text, _now()))
            if self._aside_task is None or self._aside_task.done():
                self._aside_task = self._create_task(
                    self._release_asides_task(), name="fishaudio-converse-asides"
                )
            return

        self._resume_cut()

    def _on_turn_dropped(self, event: _TurnEvent) -> None:
        self._turn_started_at.pop(str(event.get("turn_id") or ""), None)
        self._caller_heard_at = None
        self._speech_held_back = False
        # the sound was not a turn: nothing answers it, and a reply it stopped carries on
        self._cancel_speculative()
        self._resume_cut()

    def _on_reply_started(self, event: _ReplyEvent) -> None:
        reply = self._replies.get(str(event.get("reply_id")))
        if reply is None:
            return
        reply.started = True
        self._ambient_muted_at = None

    def _on_reply_progress(self, event: _ReplyEvent) -> None:
        reply = self._replies.get(str(event.get("reply_id")))
        if reply is None:
            return
        # spoken is not heard yet: the caller hears it this much later, and a cut in between
        # leaves it unheard
        heard_at = _now() + self._opts.playback_delay_ms / 1000
        reply.spoken.append((heard_at, int(event.get("spoken_chars") or 0)))
        self._push_spoken_text(reply)

    def _push_spoken_text(self, reply: _Reply) -> None:
        if reply.cut_words is not None:
            # the caller cut in: what they heard is what Fish Audio says from here on
            return
        while reply.spoken and reply.spoken[0][0] <= _now():
            _, chars = reply.spoken.popleft()
            self._push_heard_text(reply, reply.sent_text[:chars])

    def _on_reply_interrupted(self, event: _ReplyEvent) -> None:
        reply = self._replies.get(str(event.get("reply_id")))
        if reply is None:
            return
        # sent twice: when the cut starts, and with the settled text once the audio has
        reply.wire_stopped = True
        if event.get("by") != "caller":
            # stopped by the session itself, or by another reply: reply.done has the words
            return
        self._caller_heard_at = _now()
        self._cut_for_caller(
            reply, str(event.get("heard_text") or ""), settled=bool(event.get("final"))
        )

    def _cut_for_caller(self, reply: _Reply, heard_text: str, *, settled: bool) -> None:
        """Fish Audio stopped ``reply`` for the caller, who heard ``heard_text`` of it.

        Nothing more of the reply is played. The framework stops what it has queued when it is
        told that the caller took the floor, and it records the reply then, with the words it
        has: none can be added or changed later. So the words go first and the cut after them:
        the settled words if they are here within ``_CUT_SETTLE`` of the first notice, the
        newest figure if not. Until the framework is told, nothing new starts (see _settled).
        """
        if reply.closed or not reply.exposed:
            return
        reply.cut_words = heard_text
        if settled:
            self._record_cut(reply)
            if not self._cutting:
                self._carry_cut(settle=0.0)
        elif reply not in self._cutting:
            self._cutting.append(reply)
            self._carry_cut(settle=_CUT_SETTLE)

    def _record_cut(self, reply: _Reply) -> None:
        """Ends a reply the caller cut for the framework, with the words they heard."""
        if reply in self._cutting:
            self._cutting.remove(reply)
        self._close_generation(reply)

    def _carry_cut(self, *, settle: float) -> None:
        if self._cut_report is not None:
            self._cut_report.cancel()
        self._cut_report = self._create_task(
            self._report_cut_task(settle), name="fishaudio-converse-cut"
        )

    async def _report_cut_task(self, settle: float) -> None:
        try:
            if settle > 0:
                await _sleep(settle)
            for reply in list(self._cutting):
                # no longer: the caller is still hearing the agent
                self._record_cut(reply)
            # the framework reads the words on one way and hears of the cut on another
            await _sleep(_LAST_WORDS_LEAD)
            self._report_barge_in()
        finally:
            if self._cut_report is asyncio.current_task():
                # however it ended, what waits behind the cut goes on
                self._cut_report = None
                self._go_on()

    def _on_reply_done(self, event: _ReplyEvent) -> None:
        reply = self._replies.pop(str(event.get("reply_id")), None)
        if reply is None:
            return
        reply.done = True
        reply.wire_stopped = True
        if reply is self._speculative:
            self._speculative = None

        status = event.get("status")
        heard_text = str(event.get("heard_text") or "")
        unheard_text = str(event.get("unheard_text") or "")

        cut_by_caller = status == "interrupted" and event.get("by") == "caller"
        if cut_by_caller:
            # the receipt: these are the words
            self._cut_for_caller(reply, heard_text, settled=True)
        if heard_text.strip():
            self._push_heard_text(reply, heard_text)
            message = llm.ChatMessage(
                id=reply.message_id,
                role="assistant",
                content=[heard_text],
                created_at=reply.first_audio_at or _now(),
                interrupted=status == "interrupted",
            )
            if not reply.off_record:
                self._insert_message(reply, message)

        if status == "failed":
            logger.warning(
                "Fish Audio could not speak a reply",
                extra={"reason": event.get("reason"), "reply_id": reply.id},
            )

        stopped_early = status == "partial"
        resumable = reply.exposed and not reply.over
        if cut_by_caller and resumable:
            self._drop_cut()
            cut = _Cut(reply=reply, unheard_text=unheard_text)
            cut.expiry = self._create_task(
                self._expire_cut_task(cut), name="fishaudio-converse-cut"
            )
            self._cut = cut
        elif stopped_early and resumable and not reply.resumed:
            # Fish Audio stopped by itself, so nothing is coming that would resume it
            self._drop_cut()
            self._cut = _Cut(reply=reply, unheard_text=unheard_text)
            self._in_order(self._resume_cut)
        else:
            # it is not picked up again, so nothing is left to write for
            self._stop_writing(reply)

        self._close_generation(reply)

    # -- replies -----------------------------------------------------------------------

    def _new_reply(self, *, user_initiated: bool) -> _Reply:
        reply = _Reply(
            id=utils.shortuuid("reply_"),
            message_id=utils.shortuuid("item_"),
            user_initiated=user_initiated,
            message_ch=utils.aio.Chan(),
            function_ch=utils.aio.Chan(),
            text_ch=utils.aio.Chan(),
            audio_ch=utils.aio.Chan(),
        )
        self._replies[reply.id] = reply
        return reply

    def _answer(self) -> None:
        reply = self._new_reply(user_initiated=False)
        self._expose(reply)
        self._start_llm(reply)

    def _expose(
        self, reply: _Reply, *, modalities: list[Literal["text", "audio"]] | None = None
    ) -> None:
        """Hand the reply to the framework as a generation."""
        reply.exposed = True
        reply.eager_id = None

        event = llm.GenerationCreatedEvent(
            message_stream=reply.message_ch,
            function_stream=reply.function_ch,
            user_initiated=reply.user_initiated,
            response_id=reply.id,
        )
        if reply.fut is not None and not reply.fut.done():
            reply.fut.set_result(event)
        self.emit("generation_created", event)

        if reply.sent_first or modalities is not None:
            self._send_message(reply, modalities=modalities)

        held_calls = reply.held_calls
        reply.held_calls = []
        for call in held_calls:
            self._deliver_call(reply, call)

        self._maybe_close(reply)

    def _send_message(
        self, reply: _Reply, *, modalities: list[Literal["text", "audio"]] | None = None
    ) -> None:
        if reply.message_sent or reply.message_ch.closed:
            return
        reply.message_sent = True

        modalities_fut: asyncio.Future[list[Literal["text", "audio"]]] = asyncio.Future()
        modalities_fut.set_result(modalities or ["audio", "text"])
        reply.message_ch.send_nowait(
            llm.MessageGeneration(
                message_id=reply.message_id,
                text_stream=reply.text_ch,
                audio_stream=reply.audio_ch,
                modalities=modalities_fut,
            )
        )

    def _push_heard_text(self, reply: _Reply, heard_text: str) -> None:
        if reply.text_ch.closed:
            return
        delta = heard_text[reply.pushed_chars :]
        if not delta:
            return
        reply.pushed_chars = len(heard_text)
        reply.text_ch.send_nowait(delta)

    def _deliver_call(self, reply: _Reply, call: llm.FunctionCall) -> None:
        if reply.function_ch.closed or reply.off_record:
            logger.warning(
                "dropping a tool call from a reply that ended or whose conversation was replaced",
                extra={"function": call.name, "reply_id": reply.id},
            )
            return
        # a call written for an eager turn is placed after the turn that committed it
        call.created_at = _now()
        # the call belongs to the same assistant turn as what the reply says
        call.group_id = reply.message_id
        if reply.first_call_id is None:
            reply.first_call_id = call.id
        self._chat_ctx.insert(call)
        reply.function_ch.send_nowait(call)
        if not reply.sent_first:
            self._ambient_muted_at = _now()

    def _maybe_close(self, reply: _Reply) -> None:
        """Close the generation once nothing more can come of it."""
        nothing_to_say = reply.llm_done and not reply.sent_first
        if reply.exposed and (reply.done or nothing_to_say):
            reply.done = True
            self._close_generation(reply)
            self._replies.pop(reply.id, None)

    def _close_generation(self, reply: _Reply) -> None:
        if reply.closed:
            return
        if reply.cut_words is not None:
            # the words the caller heard, as far as Fish Audio has said
            self._push_heard_text(reply, reply.cut_words)
        reply.closed = True
        reply.text_ch.close()
        reply.audio_ch.close()
        reply.message_ch.close()
        reply.function_ch.close()
        if reply.fut is not None and not reply.fut.done():
            reply.fut.set_exception(llm.RealtimeError("the reply ended before it started"))
        if reply.exposed and not reply.ambient:
            self._emit_metrics(reply)

    def _cancel_reply(self, reply: _Reply) -> None:
        if reply.cancelled:
            # its audio is discarded until Fish Audio's reply.done
            return
        reply.cancelled = True
        reply.over = True
        self._stop_writing(reply)
        if reply.sent_first and not reply.wire_stopped:
            self._send(_ReplyCancel(type="reply.cancel", reply_id=reply.id))
        reply.wire_stopped = True
        if reply.exposed:
            # the framework throws away what it has not played
            self._playout_until = 0.0
        self._close_generation(reply)
        if not reply.sent_first:
            # nothing reached Fish Audio, so no reply.done will come for it
            self._replies.pop(reply.id, None)

    def _cancel_speculative(self) -> None:
        speculative = self._speculative
        if speculative is None:
            return
        self._speculative = None
        self._cancel_reply(speculative)

    def _reply_in_flight(self) -> bool:
        """Whether a reply is being said, or written for a turn Fish Audio committed."""
        return any(r.exposed and not r.done and not r.ambient for r in self._replies.values())

    def _reset_replies(self, reason: str) -> None:
        # what waited came from a connection that is gone, or asked for replies that end below
        self._waiting.clear()
        self._change_in_doubt = False
        if self._cut_report is not None:
            # no time is left to carry the cut in order
            self._cut_report.cancel()
            self._cut_report = None
            for reply in list(self._cutting):
                self._record_cut(reply)
            self._report_barge_in()
        self._cutting = []
        # no connection is left to say that the caller stopped speaking
        self._caller_speaking = False
        self._speech_held_back = False
        self._report_speech_stopped()
        for reply in list(self._replies.values()):
            reply.cancelled = True
            self._stop_writing(reply)
            if reply.fut is not None and not reply.fut.done():
                reply.fut.set_exception(llm.RealtimeError(reason))
            self._close_generation(reply)
        self._replies.clear()
        self._speculative = None
        self._ambient = None
        self._ambient_muted_at = None
        self._drop_cut()
        self._held_asides = []
        if self._aside_task is not None:
            self._aside_task.cancel()
        self._last_backchannel = ""
        self._pending_frames = []
        self._turn_started_at = {}
        self._caller_heard_at = None

    # -- writing replies ---------------------------------------------------------------

    def _create_task(
        self, coro: Coroutine[None, None, None], *, name: str = "fishaudio-converse-reply"
    ) -> asyncio.Task[None]:
        task = self._tasks.spawn(coro, name=name)
        task.add_done_callback(self._on_task_done)
        return task

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if isinstance(error, Exception):
            # one reply failed; the session itself still works
            self._emit_error(error, recoverable=True)

    def _start_llm(
        self,
        reply: _Reply,
        *,
        user_texts: list[str] | None = None,
        instructions: str | None = None,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> None:
        chat_ctx = self._chat_ctx.copy()
        for user_text in user_texts or []:
            chat_ctx.add_message(role="user", content=user_text)
        if instructions:
            chat_ctx.add_message(role="system", content=instructions)
        if not is_given(tool_choice) and self._tool_choice is not None:
            tool_choice = self._tool_choice
        tool_list = tools if is_given(tools) else self._tools.flatten()
        reply.llm_task = self._create_task(
            self._llm_task(
                reply,
                chat_ctx=chat_ctx,
                instructions=self._instructions,
                tools=tool_list,
                tool_choice=tool_choice,
            )
        )

    async def _llm_task(
        self,
        reply: _Reply,
        *,
        chat_ctx: llm.ChatContext,
        instructions: str | None,
        tools: list[llm.Tool],
        tool_choice: NotGivenOr[llm.ToolChoice],
    ) -> None:
        system_parts = [instructions] if instructions else []
        if self._opts.text_rules:
            # the rules come with the session: a reply asked for before it waits for them
            await self._ready.wait()
            system_parts.append(_text_rules_prompt(self._text_rules))
        if reply.off_record:
            # the conversation was replaced before the LLM was asked: it is not sent any more
            self._finish_writing(reply)
            return
        if system_parts:
            system_message = llm.ChatMessage(
                role="system", content=["\n\n".join(system_parts)], created_at=0.0
            )
            chat_ctx.items.insert(0, system_message)

        try:
            stream = self._llm.chat(
                chat_ctx=chat_ctx,
                tools=tools,
                tool_choice=tool_choice,
                conn_options=self._opts.conn_options,
            )
            async with stream:
                async for chunk in stream:
                    if chunk.usage is not None:
                        reply.usage = chunk.usage
                    delta = chunk.delta
                    if delta is None:
                        continue
                    if delta.content:
                        self._send_reply_text(reply, delta.content)
                    for tool_call in delta.tool_calls:
                        self._on_tool_call(reply, tool_call)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # one reply failed; the session itself still works
            self._emit_error(e, recoverable=True)

        self._finish_writing(reply)

    async def _say_task(self, reply: _Reply, text: str | AsyncIterable[str]) -> None:
        try:
            if isinstance(text, str):
                self._send_reply_text(reply, text)
            else:
                async for chunk in text:
                    self._send_reply_text(reply, chunk)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            # what was written so far is still said
            self._emit_error(e, recoverable=True)

        self._finish_writing(reply)

    def _finish_writing(self, reply: _Reply) -> None:
        writing: _Reply | None = reply
        while writing is not None:
            # a reply that was cut and picked up again ends with the reply that continues it
            writing.llm_done = True
            self._end_reply_text(writing)
            self._maybe_close(writing)
            writing = writing.continued_by

    def _on_tool_call(self, reply: _Reply, tool_call: llm.FunctionToolCall) -> None:
        if reply.continued_by is not None:
            self._on_tool_call(reply.continued_by, tool_call)
            return

        call = llm.FunctionCall(
            call_id=tool_call.call_id,
            name=tool_call.name,
            arguments=tool_call.arguments,
            extra=tool_call.extra or {},
        )
        if reply.wire_stopped or not reply.exposed:
            # not this reply's to run yet: the turn is not committed, or the reply was cut
            reply.held_calls.append(call)
            return

        if reply.sent_first:
            # say what was written before the call while the tool runs
            self._send(_ReplyText(type="reply.text", reply_id=reply.id, text="", flush=True))
        self._deliver_call(reply, call)

    def _send_reply_text(self, reply: _Reply, text: str) -> None:
        if not text:
            return
        if reply.continued_by is not None:
            self._send_reply_text(reply.continued_by, text)
            return
        if reply.wire_stopped:
            reply.unsent_tail += text
            return

        frame = _ReplyText(type="reply.text", reply_id=reply.id, text=text)
        if not reply.sent_first:
            reply.sent_first = True
            if reply.eager_id is not None:
                # Fish Audio holds the speech until it commits the turn
                frame["for"] = reply.eager_id
        self._send(frame)

        reply.sent_text += text
        if reply.exposed:
            self._send_message(reply)

    def _end_reply_text(self, reply: _Reply) -> None:
        if not reply.sent_first or reply.sent_last or reply.wire_stopped:
            return
        reply.sent_last = True
        self._send(_ReplyText(type="reply.text", reply_id=reply.id, text="", last=True))

    # -- turns the caller did not take ------------------------------------------------

    def _add_user_turn(self, item_id: str, text: str, started_at: float | None) -> None:
        message = llm.ChatMessage(
            id=item_id,
            role="user",
            content=[text],
            created_at=started_at or _now(),
        )
        self._chat_ctx.insert(message)
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=item_id,
                transcript=text,
                is_final=True,
                turn_started_at=started_at,
            ),
        )

    def _insert_message(self, reply: _Reply, message: llm.ChatMessage) -> None:
        first_call: llm.FunctionCall | None = None
        if reply.first_call_id is not None:
            found = self._chat_ctx.get_by_id(reply.first_call_id)
            if isinstance(found, llm.FunctionCall):
                first_call = found
        if first_call is None:
            self._chat_ctx.insert(message)
            return

        # the reply spoke and then called a tool: its words come before the call, though
        # their audio started after it
        message.created_at = min(message.created_at, first_call.created_at)
        index = self._chat_ctx.items.index(first_call)
        self._chat_ctx.items.insert(index, message)

    def _resume_cut(self) -> None:
        """Say the rest of the reply the caller cut, under a new reply."""
        for ended in self._replies.values():
            if ended.closed:
                # what decides whether it goes on is here before its receipt: it does not
                ended.over = True
        cut = self._take_cut()
        if cut is None or self._closing:
            return

        cut_reply = cut.reply
        llm_task = cut_reply.llm_task
        still_writing = llm_task is not None and not llm_task.done()
        text = cut.unheard_text + cut_reply.unsent_tail
        calls = cut_reply.held_calls
        cut_reply.unsent_tail = ""
        cut_reply.held_calls = []
        if not still_writing and not text.strip() and not calls:
            return

        reply = self._new_reply(user_initiated=False)
        reply.resumed = True
        self._expose(reply)
        self._send_reply_text(reply, text)
        for call in calls:
            self._deliver_call(reply, call)

        if still_writing:
            # the unheard text is said right away, and what the LLM adds follows it
            cut_reply.continued_by = reply
            reply.llm_task = llm_task
            return
        self._finish_writing(reply)

    def _take_cut(self) -> _Cut | None:
        cut = self._cut
        self._cut = None
        if cut is not None and cut.expiry is not None:
            cut.expiry.cancel()
        return cut

    def _drop_cut(self) -> None:
        """Forget the reply the caller cut: it is not picked up again."""
        cut = self._take_cut()
        if cut is not None:
            # the LLM kept writing in case the reply resumed
            self._stop_writing(cut.reply)

    def _end_replies(self) -> None:
        """Nothing said so far goes on. The framework lets a reply it is playing end, and stops it
        itself when it does not want it; no rest of any reply is said, whatever Fish Audio still
        reports, and nothing more is written for those that have ended."""
        self._drop_cut()
        for reply in self._replies.values():
            if reply.exposed:
                reply.over = True
            if reply.closed:
                self._stop_writing(reply)

    async def _expire_cut_task(self, cut: _Cut) -> None:
        await _sleep(_CUT_RESUME_WINDOW)
        if self._cut is cut:
            self._drop_cut()

    def _stop_writing(self, reply: _Reply) -> None:
        if reply.llm_task is not None:
            reply.llm_task.cancel()

    def _take_held_asides(self) -> None:
        """Adds the asides to the conversation."""
        held = self._held_asides
        self._held_asides = []
        for text, heard_at in held:
            self._add_user_turn(utils.shortuuid("fish_aside_"), text, heard_at)

    async def _release_asides_task(self) -> None:
        while self._held_asides:
            await _sleep(_ASIDE_POLL_INTERVAL)
            caller_heard_at = self._caller_heard_at
            caller_may_commit = (
                caller_heard_at is not None and _now() - caller_heard_at < _CALLER_COMMIT_WAIT
            )
            # a reply written for an eager turn already has these words
            if caller_may_commit or self._reply_in_flight() or self._speculative is not None:
                continue
            if not self._settled() or self._waiting:
                continue
            if not self._held_asides:
                return

            # nothing is in the way any more: the words get an answer of their own
            self._end_replies()
            self._take_held_asides()
            self._answer()

    # -- metrics -----------------------------------------------------------------------

    def _emit_metrics(self, reply: _Reply) -> None:
        duration = _now() - reply.created_at
        ttft: float | None = None
        if reply.first_audio_at is not None:
            ttft = reply.first_audio_at - reply.created_at

        # the LLM's own count; it reads and writes text only
        tokens = reply.usage or TokenUsage()
        if tokens.input_text_tokens is None:
            tokens = tokens.model_copy(update={"input_text_tokens": tokens.input_tokens})
        if tokens.output_text_tokens is None:
            tokens = tokens.model_copy(update={"output_text_tokens": tokens.output_tokens})

        tokens_per_second = 0.0
        if duration > 0:
            tokens_per_second = tokens.output_tokens / duration

        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                request_id=reply.id,
                timestamp=reply.created_at,
                label=self._realtime_model.label,
                duration=duration,
                ttft=ttft,
                cancelled=reply.cancelled,
                tokens=tokens,
                tokens_per_second=tokens_per_second,
                metadata=Metadata(
                    model_name=self._llm.model,
                    model_provider=self._llm.provider,
                ),
            ),
        )


def _audio_frame(data: bytes) -> rtc.AudioFrame:
    return rtc.AudioFrame(
        data=data,
        sample_rate=SAMPLE_RATE,
        num_channels=NUM_CHANNELS,
        samples_per_channel=len(data) // 2,
    )


def _fade_out(data: bytes) -> bytes:
    """The start of ``data``, faded to silence."""
    samples = np.frombuffer(data, dtype=np.int16)
    fade_samples = min(len(samples), SAMPLE_RATE * _FADE_OUT_MS // 1000)
    ramp = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    faded = samples[:fade_samples].astype(np.float32) * ramp
    return faded.astype(np.int16).tobytes()


def _split_reply_text(frame: _ReplyText, max_bytes: int) -> list[_ReplyText]:
    """``frame`` as frames whose text fits: what it answers is on the first of them, and what
    ends with it on the last."""
    pieces = _split_utf8(frame["text"], max_bytes)
    frames = [_ReplyText(type="reply.text", reply_id=frame["reply_id"], text=p) for p in pieces]
    if "for" in frame:
        frames[0]["for"] = frame["for"]
    if "flush" in frame:
        frames[-1]["flush"] = frame["flush"]
    if "last" in frame:
        frames[-1]["last"] = frame["last"]
    return frames


def _split_utf8(text: str, max_bytes: int) -> list[str]:
    """Split text into pieces of at most ``max_bytes`` UTF-8 bytes each."""
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]

    pieces: list[str] = []
    piece = ""
    piece_bytes = 0
    for char in text:
        char_bytes = len(char.encode("utf-8"))
        if piece and piece_bytes + char_bytes > max_bytes:
            pieces.append(piece)
            piece = ""
            piece_bytes = 0
        piece += char
        piece_bytes += char_bytes
    if piece:
        pieces.append(piece)
    return pieces


def _text_rules_prompt(text_rules: _TextRules) -> str:
    """Fish Audio's rules for text its voice will speak, as lines for the system prompt."""
    lines = [
        "Your replies are spoken aloud word for word by a voice model.",
        "- Write only the words to say. No markdown, lists, emojis or stage directions.",
        "- Chat history shows only what the user heard of your replies before interrupting.",
    ]

    if text_rules.get("numbers") == "spoken":
        lines.append("- Write numbers as spoken words, for example 'twenty five'.")
    if text_rules.get("ack_in_t") is False:
        lines.append(
            "- Do not open a reply with an acknowledgement such as 'Okay,', 'Sure,' or "
            "'Got it,'. The voice adds its own."
        )

    avoid = text_rules.get("avoid") or []
    if "colon" in avoid:
        lines.append("- Do not put a colon after a word. Use a comma instead.")
    if "semicolon" in avoid:
        lines.append("- Do not use semicolons. Use commas or separate sentences.")
    if "spaced_dash" in avoid:
        lines.append("- Do not use dashes between words. Use commas instead.")
    return "\n".join(lines)
