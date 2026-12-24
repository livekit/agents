from __future__ import annotations

import asyncio
import dataclasses
import functools
import os
import time
import uuid
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal

from livekit import rtc

from ... import inference, llm, stt
from ..._exceptions import APIError
from ..._token_mode import token_mode_token
from ...log import logger
from ...types import NOT_GIVEN, NotGivenOr
from ...utils import EventEmitter, aio, is_given
from ...utils.misc import is_cloud
from ...utils.participant import wait_for_participant_attribute, wait_for_track_publication
from ..agent import AgentTask
from . import _fsm, _inference
from ._chat_context import (
    AMDChatContext,
    AMDRequest,
    AMDTranscriptSource,
    Turn,
    update_transcript,
)
from ._stt import AMDTranscriber, LateAMDFinal
from .events import (
    AMDCategory,
    AMDCompletedEvent,
    AMDLifecycle,
    AMDMenuObservedEvent,
    AMDPredictionEvent,
    AMDReason,
)

if TYPE_CHECKING:
    from .._turn_hooks import TurnHooks
    from ..agent import Agent
    from ..agent_session import AgentSession
    from ..events import (
        AgentFalseInterruptionEvent,
        AgentStateChangedEvent,
        FunctionToolsExecutedEvent,
        SpeechCreatedEvent,
        UserInputTranscribedEvent,
        UserStateChangedEvent,
    )
    from ..speech_handle import SpeechHandle

_DEFAULT_MAX_INFERENCE_TIMEOUTS = 3  # Allow transient delays before abandoning detection.
_MACHINE_SILENCE_THRESHOLD = 1.5  # Wait for a pause before replying to machines.
_MENU_TIMEOUT = 5.0  # Stop optional menu work before it becomes stale.
_TRACK_PUBLICATION_TIMEOUT = 5.0
# The AMD STT finalizes a sentence a little after the session commits it (about 0.1 to 0.2 s
# for cartesia/ink-whisper). Classify the turn once that final arrives, or after this wait.
_LATE_AMD_FINAL_WAIT = 0.3
_MACHINE_CATEGORIES = frozenset(
    {
        AMDCategory.MACHINE_SCREENING,
        AMDCategory.MACHINE_VM,
        AMDCategory.MACHINE_IVR,
        AMDCategory.MACHINE_UNAVAILABLE,
    }
)
# machine stages that AMD answers with stage instructions
_REPLY_STAGES = _MACHINE_CATEGORIES - {AMDCategory.MACHINE_UNAVAILABLE}

_DEFAULT_SCREENING_INSTRUCTIONS = (
    "Call state: automated call screening. Answer the screening assistant's latest "
    "prompt briefly. Use what you know about who you are and why you are calling. "
    "Then wait for its next prompt."
)
_DEFAULT_VOICEMAIL_INSTRUCTIONS = (
    "Call state: voicemail. Deliver one concise, self-contained message. "
    "State who you are, why you are calling, and the next step for the recipient."
)
_DEFAULT_IVR_INSTRUCTIONS = (
    "Call state: an automated phone menu. Use the participant's actual prompt and "
    "the purpose of this call to choose the next step. Use send_dtmf_events for an "
    "explicit keypad choice, or give a short spoken answer when requested. "
    "Do not invent a menu option. After the action, wait for the next prompt."
)
_DEFAULT_HUMAN_INSTRUCTIONS = (
    "Call state: a human has answered. The latest participant turn is from "
    "the human, not the automated system. Earlier automated prompts no longer "
    "apply. Respond to the human's latest message and continue the call normally. "
    "Do not resume a response to an earlier automated prompt."
)


@dataclass(frozen=True)
class AMDOptions:
    idle_timeout: float
    voicemail_idle_timeout: float
    wait_timeout: float | None
    timeout: float
    inference_timeout: float
    machine_silence_threshold: float
    max_uncertain_turns: int
    max_inference_timeouts: int


@dataclass(frozen=True)
class ReplyDecision:
    allow: bool
    instructions_for: AMDCategory | None = None
    track_voicemail: bool = False


@dataclass
class _AMDResources:
    """Resources and saved settings from ``__aenter__`` until completion."""

    agent: Agent
    llm: llm.LLM | llm.DecisionModel
    completion: asyncio.Future[AMDCompletedEvent]
    stt: AMDTranscriber
    session_allow_interruptions: bool
    agent_allow_interruptions: NotGivenOr[bool]


@dataclass
class _AMDTurnHooks:
    _amd: AMD
    _turn_id: int | None = None
    _track_voicemail: bool = False
    _reply_words: bool = False
    reply_instructions: str | None = None

    @property
    def gates_replies(self) -> bool:
        return self._amd._gates_replies

    def on_user_turn_committed(self, transcript: str, end_of_turn_delay: float | None) -> TurnHooks:
        return self._amd._on_user_turn_committed(transcript, end_of_turn_delay)

    def on_user_turn_completed(self) -> None:
        self._amd._update_idle()

    def on_reply_generation(
        self, tools: list[llm.Tool | llm.Toolset]
    ) -> list[llm.Tool | llm.Toolset]:
        return self._amd._on_reply_generation(tools)

    async def should_reply(self, chat_ctx: llm.ChatContext) -> bool:
        if not self.gates_replies:
            return True
        # decide now: a later turn's prediction can arrive while the reply plays
        self._reply_words = self._amd._shows_agent_words
        if self._turn_id is None:
            return not self._amd._forbids_reply and not self._amd._should_wait
        decision = await self._amd._should_reply(self._turn_id, chat_ctx)
        self._track_voicemail = decision.track_voicemail
        self._reply_words = self._amd._shows_agent_words
        if decision.instructions_for is not None:
            self.reply_instructions = self._amd._get_instructions(decision.instructions_for)
        return decision.allow

    def on_agent_turn_committed(self, handle: SpeechHandle) -> None:
        if handle in self._amd._reply_words:
            self._amd._reply_words[handle] = self._reply_words
        if self._turn_id is not None and self._turn_id == self._amd._held_turn_id:
            self._amd._held_reply = handle
        if self._track_voicemail:
            assert self._turn_id is not None
            self._amd._track_voicemail(self._turn_id, handle)


class AMD(EventEmitter[Literal["amd_prediction", "amd_completed", "amd_menu_observed"]]):
    """Multi-turn answering-machine detection.

    Start an AgentSession before entering AMD. Enter AMD before creating a SIP
    participant. execute() waits for completion, not the first machine prediction,
    unless that stage's instructions are None.
    The SDK owns classification and stage control. Models can use any provider.

    AMD uses the customer's current Agent. Realtime models require client-side
    turn detection, session or AMD STT, and per-response tool
    control. Agent handoffs during AMD are not supported. Normal hooks, interruptions,
    playback, and StopResponse stay in AgentSession. Menu events are informational
    and never execute actions.
    AMD enables interruptions on the session and current Agent, then restores
    their settings when detection finishes. Direct speech generation during AMD
    is not supported. To let the agent speak first, set opening_text or
    opening_instructions.

    Ungated AMD (``gate_replies=False``) only listens and classifies. It does not
    hold, cancel, or change a reply. The limits on realtime models, agent handoffs,
    and direct speech generation do not apply to it. Use it when you do not want
    the agent to interact with machines.

    Example:
        async with AMD(session) as amd:
            result = await amd.execute()

    Args:
        session: Started session whose participant audio and client-side EOT to use.
        llm: Classification and menu model. When omitted, use
            ``google/gemma-4-31b-it`` if LiveKit Cloud credentials are
            available; otherwise use the current Agent's LLM. Pass None to
            always use the current Agent's LLM, for example to keep AMD within
            the quota of the session's models. A string selects a LiveKit
            Inference model. AMD logs the selected models when it starts.
            A DecisionModel that supports choice decisions and text input
            classifies, but AMD
            then skips menu extraction. Calls use
            ``session.conn_options.llm_conn_options``. Supplied models stay
            open when AMD completes.
        stt: Optional streaming STT model for AMD. When omitted, use
            ``cartesia/ink-whisper`` if LiveKit Cloud credentials are available;
            otherwise use only the session transcript. Pass None to always use
            only the session transcript, with no extra STT usage. With session
            STT configured, the
            classifier sees both transcripts of each turn. A string selects a
            LiveKit Inference model.
        participant_identity: Select the participant before placing an outbound call.
            When omitted, AMD listens to the participant that room I/O links.
        wait_until_answered: Discard pre-answer audio from AMD and AgentSession
            when True. When False, listen to subscribed SIP early media.
        gate_replies: When True (the default), AMD holds each reply until its turn has
            a prediction, then allows, denies, or directs it. When False, AMD only
            listens and classifies. The agent replies as it does without AMD, before
            the prediction arrives. AMD completes at the first ``human`` or machine
            prediction. Then you interrupt the agent, hang up, or continue. When the
            session detects the turns, AMD takes its turns and transcripts as it
            does with the gate, but the session keeps its min_words filter, and AMD
            gets no turn that the filter drops. With a realtime model that detects
            turns itself, AMD classifies each final transcript when it arrives: the
            AMD STT's, or the session's when AMD has no STT. A final can hold only
            a part of what the participant says, and each ``uncertain`` prediction
            for a final counts toward max_uncertain_turns.
            AMD ignores the stage instructions, human_instructions, and
            machine_silence_threshold. ``say()``, ``generate_reply()``, and agent
            handoffs stay available.
        screening_instructions: Instructions for each screening turn. None
            completes AMD when the call enters screening, without a reply.
        voicemail_instructions: Instructions for one successfully played voicemail
            message. None completes AMD at the first voicemail prediction, without
            a message.
        ivr_instructions: Instructions for each IVR turn. The SDK supplies a DTMF
            tool only to IVR reply generations. None completes AMD when the call
            enters IVR, without a reply or menu extraction.
        human_instructions: Temporary instructions for the first human turn after
            a machine stage. Skipped if no machine stage preceded the human. None
            keeps the Agent's own instructions.
        opening_text: Fixed text that the agent says first, when AMD starts listening.
            With ``wait_until_answered``, that is after the SIP answer. Requires a TTS
            model or a realtime model that supports ``say()``. Set at most one of
            opening_text and opening_instructions. None (the default) lets the
            participant speak first. The opening is skipped if the participant is
            already speaking, and cancelled, without a retry, if the participant starts
            speaking before it plays. Once it plays, participant speech
            interrupts it as usual. Do not also start speech before AMD, such as a reply
            in ``on_enter``: AMD holds that speech, and the opening waits behind it.
            With a realtime model, a cancelled opening can stay in the model's
            server-side history.
        opening_instructions: Instructions for a reply that the agent generates and
            says first, when AMD starts listening. The reply cannot call tools,
            unless a realtime model takes no tool choice for one reply. Set at most
            one of opening_text and opening_instructions. The opening follows the
            same rules as opening_text.
        idle_timeout: Silent, inactive time before AMD completes outside voicemail.
        voicemail_idle_timeout: Silent, inactive time in voicemail. Starts after
            playback finishes, to allow a delayed post-message menu to arrive.
        wait_timeout: Seconds of inactivity after a ``wait`` prediction before AMD
            completes with reason ``wait_timeout``. Overrides the stage's idle timeout
            until the next prediction. Set to zero to finish as soon as AMD is idle.
            AMD waits for active endpointing and up to 300 ms for a missing AMD transcript
            before starting this timer. By default, the timer is disabled.
        timeout: Hard limit from the start of listening. Tune it for your calls:
            lower it when AMD only needs to tell a person from a machine and the
            agent need not answer one, and raise it when the agent must get
            through screeners, IVR menus, or hold queues.
        inference_timeout: Prediction deadline per committed turn. Late results are ignored.
        machine_silence_threshold: Continuous participant silence before a machine
            reply plays. Includes silence before and during classification. Pipeline
            reply generation starts before the silence ends; realtime generation
            starts after it.
            Predictions update the category immediately. Replies outside a machine
            stage do not wait. Set to zero to disable the extra silence wait.
        max_uncertain_turns: Consecutive uncertain predictions before completion
            with the current stage. A wait prediction resets the count.
        max_inference_timeouts: Prediction timeouts before completion. A valid
            prediction resets the count.
    """

    _DEFAULT_LLM_MODEL: str = "google/gemma-4-31b-it"
    _DEFAULT_STT_MODEL: str = "cartesia/ink-whisper"

    def __init__(
        self,
        session: AgentSession,
        *,
        llm: NotGivenOr[llm.LLM | llm.DecisionModel | str | None] = NOT_GIVEN,
        stt: NotGivenOr[stt.STT | str | None] = NOT_GIVEN,
        participant_identity: NotGivenOr[str] = NOT_GIVEN,
        wait_until_answered: bool = True,
        gate_replies: bool = True,
        screening_instructions: str | None = _DEFAULT_SCREENING_INSTRUCTIONS,
        voicemail_instructions: str | None = _DEFAULT_VOICEMAIL_INSTRUCTIONS,
        ivr_instructions: str | None = _DEFAULT_IVR_INSTRUCTIONS,
        human_instructions: str | None = _DEFAULT_HUMAN_INSTRUCTIONS,
        opening_text: str | None = None,
        opening_instructions: str | None = None,
        idle_timeout: float = 10.0,
        voicemail_idle_timeout: float = 10.0,
        wait_timeout: float | None = None,
        timeout: float = 60.0,
        inference_timeout: float = 2.0,
        machine_silence_threshold: float = _MACHINE_SILENCE_THRESHOLD,
        max_uncertain_turns: int = 3,
        max_inference_timeouts: int = _DEFAULT_MAX_INFERENCE_TIMEOUTS,
    ) -> None:
        super().__init__()
        if (
            min(idle_timeout, voicemail_idle_timeout, timeout, inference_timeout) <= 0
            or max_uncertain_turns < 1
        ):
            raise ValueError("amd timeouts and max_uncertain_turns must be positive")
        if wait_timeout is not None and wait_timeout < 0:
            raise ValueError("wait_timeout must be non-negative")
        if max_inference_timeouts < 1:
            raise ValueError("max_inference_timeouts must be positive")
        if machine_silence_threshold < 0:
            raise ValueError("machine_silence_threshold must be non-negative")
        if opening_text is not None and opening_instructions is not None:
            raise ValueError("set either opening_text or opening_instructions, not both")
        if opening_text is not None and not opening_text.strip():
            raise ValueError("opening_text must not be empty")
        if opening_instructions is not None and not opening_instructions.strip():
            raise ValueError("opening_instructions must not be empty")
        llm_source = "custom" if llm is not None else "session"
        stt_source = "custom" if stt is not None else "session"
        if not is_given(llm) or not is_given(stt):
            api_key = os.getenv("LIVEKIT_INFERENCE_API_KEY") or os.getenv("LIVEKIT_API_KEY")
            api_secret = os.getenv("LIVEKIT_INFERENCE_API_SECRET") or os.getenv(
                "LIVEKIT_API_SECRET"
            )
            auto_select = is_cloud(os.getenv("LIVEKIT_URL", "")) and (
                (bool(api_key) and bool(api_secret)) or token_mode_token() is not None
            )
            if not is_given(llm):
                llm = self._DEFAULT_LLM_MODEL if auto_select else None
                llm_source = "default" if auto_select else "session"
            if not is_given(stt):
                stt = self._DEFAULT_STT_MODEL if auto_select else None
                stt_source = "default" if auto_select else "session"

        self._session = session
        self._model_sources = (llm_source, stt_source)
        self._turn_hooks = _AMDTurnHooks(self)
        self._owns_llm = isinstance(llm, str)
        self._llm_model = llm if isinstance(llm, str) else None
        self._llm = None if isinstance(llm, str) else llm
        self._owns_stt = isinstance(stt, str)
        self._stt_model = stt if isinstance(stt, str) else None
        self._stt = None if isinstance(stt, str) else stt
        if self._stt is not None and not self._stt.capabilities.streaming:
            raise ValueError("amd requires a streaming STT")
        self._participant_identity = participant_identity
        self._wait_until_answered = wait_until_answered
        self._gates_replies = gate_replies
        self._instructions: dict[AMDCategory, str | None] = {
            AMDCategory.MACHINE_SCREENING: screening_instructions,
            AMDCategory.MACHINE_VM: voicemail_instructions,
            AMDCategory.MACHINE_IVR: ivr_instructions,
            AMDCategory.HUMAN: human_instructions,
        }
        if not gate_replies:
            self._instructions = dict.fromkeys(self._instructions)

        self._opening_text = opening_text
        self._opening_instructions = opening_instructions
        self._opening: SpeechHandle | None = None
        self._opening_played = False
        self._starting_opening = False
        self._options = AMDOptions(
            idle_timeout=idle_timeout,
            voicemail_idle_timeout=voicemail_idle_timeout,
            wait_timeout=wait_timeout,
            timeout=timeout,
            inference_timeout=inference_timeout,
            machine_silence_threshold=machine_silence_threshold,
            max_uncertain_turns=max_uncertain_turns,
            max_inference_timeouts=max_inference_timeouts,
        )
        self._uncertain_turns = 0
        self._inference_timeouts = 0

        self._hard_deadline: float | None = None
        self._inference_deadline: float | None = None
        self._idle_deadline: float | None = None
        self._lifecycle = AMDLifecycle.INITIALIZED
        self._completion_reason = AMDReason.CANCELLED
        self._previous_stage: AMDCategory | None = None
        self._had_machine_stage = False
        self._likely_human = False  # a likely human prediction, counted as uncertain
        self._state = AMDCategory.UNCERTAIN
        self._category = AMDCategory.UNCERTAIN  # latest prediction, may be wait
        self._should_wait = False
        self._chat_ctx = AMDChatContext()
        self._turns: dict[int, Turn] = {}
        self._turn_id = 0
        self._started_at: float | None = None
        self._speech_started_at: float | None = None
        self._speech_ended_at: float | None = None
        self._speech_duration = 0.0
        self._speech_since_commit = False
        self._pending_turn: Turn | None = None
        self._awaiting_amd_final = False
        self._latest: AMDPredictionEvent | None = None
        self._run: _AMDResources | None = None
        self._speeches: set[SpeechHandle] = set()
        # whether each speech's reply shows its words in the classifier history
        self._reply_words: dict[SpeechHandle, bool] = {}
        self._item_callbacks: dict[SpeechHandle, Callable[..., None]] = {}
        self._held_turn_id: int | None = None
        self._held_reply: SpeechHandle | None = None

        self._session_id = uuid.uuid4().hex
        self._control_prefix = f"amd_{uuid.uuid4().hex}_"

        self._voicemail_turn_id: int | None = None
        self._voicemail_message_played = False
        self._voicemail_handle: SpeechHandle | None = None
        self._voicemail_audio_start = 0

        self._prediction_changed = asyncio.Event()
        self._classifier_atask: asyncio.Task[None] | None = None
        self._menu_atask: asyncio.Task[None] | None = None
        self._finish_atask: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._subscriptions: list[tuple[EventEmitter[Any], str, Callable[..., Any]]] = []
        self._timer: asyncio.TimerHandle | None = None

    @property
    def _resources(self) -> _AMDResources:
        if self._run is None:
            raise RuntimeError("enter AMD before use")
        return self._run

    @property
    def lifecycle(self) -> AMDLifecycle:
        """Current lifecycle state of this AMD run."""
        return self._lifecycle

    @property
    def _server_turn_detection(self) -> bool:
        """Whether the current Agent's realtime model detects the turns."""
        activity = self._session._activity
        return bool(activity and activity._rt_turn_detection_enabled)

    @property
    def _blocks_session_audio(self) -> bool:
        return self.lifecycle not in {AMDLifecycle.ACTIVE, AMDLifecycle.FINISHED}

    async def __aenter__(self) -> AMD:
        activity = self._session._activity
        if activity is None:
            raise RuntimeError("start AgentSession before entering AMD")
        # not _is_closing(): shutdown() keeps its finished close task, also after a restart
        closing_task = self._session._closing_task
        if self._session._closing or (closing_task and not closing_task.done()):
            # the close has already stopped the AMD it knows of, so nothing would stop this one
            raise RuntimeError("AgentSession is closing")
        if activity._new_turns_blocked or self._session._next_activity is not None:
            raise RuntimeError("wait for the agent handoff to finish before entering AMD")
        if isinstance(activity.agent, AgentTask) and self._gates_replies:
            raise RuntimeError("finish the AgentTask before entering AMD")
        session_stt = activity.stt is not None
        amd_stt = self._stt is not None or self._stt_model is not None
        server_turn_detection = activity._rt_turn_detection_enabled
        if isinstance(activity.llm, llm.RealtimeModel):
            capabilities = activity.llm.capabilities
            if self._gates_replies:
                if server_turn_detection:
                    raise ValueError(
                        "amd requires client-side turn detection with realtime models; "
                        "set gate_replies=False to only detect"
                    )
                if (
                    capabilities.auto_tool_reply_generation
                    or not capabilities.per_response_tool_choice
                ):
                    raise ValueError(
                        "amd requires a realtime model with per-response tools and "
                        "client-controlled tool replies; set gate_replies=False to only detect"
                    )
            if not server_turn_detection:
                if not session_stt and not amd_stt:
                    raise ValueError("amd requires session STT or AMD STT with realtime models")
            elif not amd_stt:
                if not session_stt and not capabilities.user_transcription:
                    raise ValueError(
                        "amd requires session STT, AMD STT, or user transcription with "
                        "server-side turn detection"
                    )
                if capabilities.user_transcription:
                    logger.warning(
                        "amd classifies the realtime model's own transcript, which arrives "
                        "late; set an AMD STT to detect faster"
                    )
        if self._session.amd:
            raise RuntimeError("amd is already active")
        if self._session.options.ivr_detection or self._session._ivr_activity is not None:
            raise ValueError("please disable session-level ivr_detection when using AMD")

        model = self._llm or activity.llm
        if self._llm_model is None and not isinstance(model, (llm.LLM, llm.DecisionModel)):
            raise ValueError("amd requires an LLM or a decision model for classification")
        if (
            isinstance(model, llm.DecisionModel)
            and "choice" not in model.capabilities.decision_kinds
        ):
            raise ValueError("amd requires a decision model that supports choice decisions")
        if (
            isinstance(model, llm.DecisionModel)
            and "text" not in model.capabilities.input_modalities
        ):
            raise ValueError("amd requires a decision model that takes text input")
        if (
            self._opening_text is not None
            and activity.tts is None
            and not (
                isinstance(activity.llm, llm.RealtimeModel)
                and activity.llm.capabilities.supports_say
            )
        ):
            raise ValueError(
                "amd opening_text requires a TTS model or a realtime model that supports say()"
            )
        if self._opening_instructions is not None and activity.llm is None:
            raise ValueError("amd opening_instructions requires an LLM on the session")

        if self.lifecycle is not AMDLifecycle.INITIALIZED:
            raise RuntimeError("use a new AMD instance for each run")

        try:
            if self._llm_model is not None:
                self._llm = inference.LLM.from_model_string(self._llm_model)
            if self._stt_model is not None:
                self._stt = inference.STT.from_model_string(self._stt_model)
            if self._stt is not None and not self._stt.capabilities.streaming:
                raise ValueError("amd requires a streaming STT")
            model = self._llm or activity.llm
            assert isinstance(model, (llm.LLM, llm.DecisionModel))
            self._run = _AMDResources(
                agent=activity.agent,
                llm=model,
                completion=asyncio.get_running_loop().create_future(),
                stt=AMDTranscriber(
                    self._stt,
                    self._session.conn_options.stt_conn_options,
                    session_stt=session_stt and not server_turn_detection,
                ),
                session_allow_interruptions=self._session.options.interruption["enabled"],
                agent_allow_interruptions=activity.agent.allow_interruptions,
            )
        except BaseException:
            self._lifecycle = AMDLifecycle.FINISHED
            await self._close_resources()
            raise

        llm_source, stt_source = self._model_sources
        # AMD defaults use their own model quotas, apart from the session's models
        source = next((s for s in self._model_sources if s != "default"), "default")
        logger.info(
            "initialized AMD models",
            extra={
                "llm": f"{model.provider}/{model.model}",
                "llm_source": llm_source,
                "stt": f"{self._stt.provider}/{self._stt.model}"
                if self._stt is not None
                else "session transcript only",
                "stt_source": stt_source,
                "model_source": source,
            },
        )

        self._lifecycle = AMDLifecycle.PENDING
        try:
            self._started_at = time.time()
            self._session._amd = self
            self._session._turn_hooks = self._turn_hooks
            if self._gates_replies:
                self._session.options.interruption["enabled"] = True
                activity.agent._allow_interruptions = True
                activity._pause_authorization()

            self._subscriptions = [
                (self._session, "user_state_changed", self._on_user_state_changed),
                (self._session, "user_input_transcribed", self._on_user_input_transcribed),
                (self._session, "function_tools_executed", self._on_function_tools_executed),
                (self._session, "speech_created", self._on_speech_created),
                (self._session, "agent_state_changed", self._on_agent_state_changed),
                (self._session, "agent_false_interruption", self._on_false_interruption),
                (self._run.stt, "user_input_transcribed", self._on_amd_user_input_transcribed),
            ]
            if self._session._room_io:
                room = self._session._room_io.room
                self._subscriptions.append(
                    (room, "participant_disconnected", self._on_disconnected)
                )
                if is_given(self._participant_identity):
                    self._session._room_io.set_participant(self._participant_identity)

            for emitter, event, handler in self._subscriptions:
                emitter.on(event, handler)
            # speech queued before AMD, such as a greeting, can play during detection
            queued = [speech for _, _, speech in activity._speech_q]
            for speech in [activity.current_speech, *queued]:
                if speech is not None:
                    self._watch_reply(speech)
            self._spawn(self._setup_listening())
        except BaseException:
            await self.aclose()
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self.lifecycle is AMDLifecycle.INITIALIZED:
            return
        self._finish(AMDReason.CANCELLED)
        if self._finish_atask is not None:
            await asyncio.shield(self._finish_atask)

    async def execute(self) -> AMDCompletedEvent:
        return await asyncio.shield(self._resources.completion)

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if self.lifecycle is AMDLifecycle.ACTIVE:
            self._resources.stt.push_audio(frame)

    async def _setup_listening(self) -> None:

        def _start_listening() -> None:
            if self.lifecycle is not AMDLifecycle.PENDING:
                return
            self._hard_deadline = time.monotonic() + self._options.timeout
            self._lifecycle = AMDLifecycle.ACTIVE
            if self._session.user_state == "speaking":
                self._speech_started_at = time.monotonic()
                self._speech_since_commit = True
            self._update_idle()
            logger.info("amd started listening", extra={"session_id": self._session_id})
            self._start_opening()

        try:
            if not self._session._room_io:
                _start_listening()
                return
            linked_io = self._session._room_io
            room = linked_io.room

            async def _wait_for_audio() -> rtc.RemoteTrackPublication:
                if is_given(self._participant_identity):
                    identity = self._participant_identity
                else:
                    # the participant AgentSession hears, not any other audio publisher
                    identity = (await linked_io._wait_for_linked_participant()).identity
                return await wait_for_track_publication(
                    room=room,
                    identity=identity,
                    kind=rtc.TrackKind.KIND_AUDIO,
                    wait_for_subscription=True,
                )

            publication = await asyncio.wait_for(
                _wait_for_audio(), timeout=_TRACK_PUBLICATION_TIMEOUT
            )
            publisher = next(
                (
                    p
                    for p in room.remote_participants.values()
                    if publication.sid in p.track_publications
                ),
                None,
            )
            if publisher is None:
                self._finish(AMDReason.PARTICIPANT_MISSING)
                return
            self._participant_identity = publisher.identity
            if (
                self._wait_until_answered
                and publisher.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
            ):
                await wait_for_participant_attribute(
                    room, identity=publisher.identity, attribute="sip.callStatus", value="active"
                )
            if self.lifecycle is not AMDLifecycle.FINISHED:
                _start_listening()
        except (RuntimeError, asyncio.TimeoutError):
            reason = AMDReason.PARTICIPANT_MISSING
            if (room_io := self._session._room_io) and not room_io.room.isconnected():
                reason = AMDReason.PARTICIPANT_DISCONNECTED
            self._finish(reason)

    # region: hooks

    def _on_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        if participant.identity == self._participant_identity:
            self._finish(AMDReason.PARTICIPANT_DISCONNECTED)

    def _on_function_tools_executed(self, event: FunctionToolsExecutedEvent) -> None:
        if self.lifecycle not in {AMDLifecycle.PENDING, AMDLifecycle.ACTIVE}:
            return
        if event.has_agent_handoff and self._gates_replies:
            event.cancel_agent_handoff()
            logger.warning("agent handoff cancelled while AMD is running")
        assert self._started_at is not None
        for call, output in event.zipped():
            if call.created_at >= self._started_at:
                self._chat_ctx.add_tool_result(call, output)

    def _on_speech_item_added(self, handle: SpeechHandle, item: llm.ChatItem) -> None:
        if self.lifecycle not in {AMDLifecycle.PENDING, AMDLifecycle.ACTIVE}:
            return
        assert self._started_at is not None
        if (
            isinstance(item, llm.ChatMessage)
            and item.role == "assistant"
            and item.text_content
            and item.created_at >= self._started_at
        ):
            words = self._reply_words.get(handle, False)
            self._chat_ctx.add_agent_reply(item.created_at, item.text_content, words=words)

    @property
    def _shows_agent_words(self) -> bool:
        """Whether the next turn may answer the agent's words.

        True after a likely human turn, or after an uncertain turn in a menu or screener.
        """
        return self._likely_human or (
            self._state in _fsm.LIKELY_HUMAN_STAGES and self._category is AMDCategory.UNCERTAIN
        )

    def _on_user_state_changed(self, event: UserStateChangedEvent) -> None:
        if self.lifecycle is not AMDLifecycle.ACTIVE:
            return
        now = time.monotonic()
        # Anchor the Unix speech boundary to the monotonic clock, preserving delayed edges.
        delay = (
            max(0, time.time() - event.speech_timestamp)
            if event.speech_timestamp is not None
            else 0
        )
        if event.new_state == "speaking":
            self._speech_started_at = now - delay
            self._speech_ended_at = None
            self._speech_since_commit = True
            if self._opening is not None and not self._opening_played:
                # the participant spoke first: their turn gets a normal reply instead
                self._opening._cancel()
                self._opening = None
        elif event.old_state == "speaking":
            if self._speech_started_at is not None:
                self._speech_duration += max(0.0, now - delay - self._speech_started_at)
            self._speech_started_at = None
            self._speech_ended_at = now - delay
        self._prediction_changed.set()
        self._update_idle()

    def _on_user_input_transcribed(self, event: UserInputTranscribedEvent) -> None:
        if event.is_final:
            self._on_final_transcript(event.transcript, "session")

    def _on_amd_user_input_transcribed(self, event: UserInputTranscribedEvent) -> None:
        self._on_final_transcript(event.transcript, "amd")

    def _on_final_transcript(self, transcript: str, source: AMDTranscriptSource) -> None:
        if self.lifecycle is not AMDLifecycle.ACTIVE:
            return
        transcriber = self._resources.stt
        if source == "session":
            if self._server_turn_detection and transcriber.amd_stt_active:
                return
            transcriber.push_transcript(transcript)
        if self._server_turn_detection and transcript.strip() and not self._check_hard_timeout():
            # use each STT final when no turn events reach AMD
            self._commit_turn("", None)

    def _on_user_turn_committed(
        self, transcript: str, end_of_turn_delay: float | None
    ) -> TurnHooks:
        if not self._gates_replies:
            if (
                self.lifecycle is AMDLifecycle.ACTIVE
                and not self._server_turn_detection
                and not self._check_hard_timeout()
            ):
                self._commit_turn(transcript, end_of_turn_delay)
            return self._turn_hooks
        if self.lifecycle is not AMDLifecycle.ACTIVE or self._check_hard_timeout():
            return self._turn_hooks
        if activity := self._session._activity:
            activity._pause_authorization()
        if self._held_reply is not None:
            self._held_reply._cancel()
        self._held_turn_id = self._held_reply = None
        turn = self._commit_turn(transcript, end_of_turn_delay)
        return _AMDTurnHooks(self, turn.turn_id)

    def _commit_turn(self, transcript: str, end_of_turn_delay: float | None) -> Turn:
        """End the open turn and classify it."""
        turn_transcript = self._resources.stt.end_turn(transcript, late_wait=_LATE_AMD_FINAL_WAIT)
        late_final = self._resources.stt.late_final
        now = time.monotonic()
        speaking = self._session.user_state == "speaking"
        if not speaking and not self._speech_since_commit:
            # No speech edge since the last commit: use the EOT silence estimate.
            self._speech_ended_at = now - max(0.0, end_of_turn_delay or 0)
        duration, self._speech_duration = self._speech_duration, 0.0
        if speaking and self._speech_started_at is not None:
            duration += max(0.0, now - self._speech_started_at)
            self._speech_started_at = now
        self._speech_since_commit = False
        self._turn_id += 1
        turn = Turn(
            turn_id=self._turn_id,
            committed_at=now,
            transcript=turn_transcript,
            speech_duration=duration,
        )
        self._turns[turn.turn_id] = turn
        self._voicemail_turn_id = None
        self._awaiting_amd_final = late_final is not None and not turn_transcript.transcript
        if turn_transcript.transcript:
            self._start_classification(turn, late_final)
            self._add_realtime_transcript(turn)
        elif late_final is not None:
            # no text yet, without session STT: classify once the AMD final arrives
            self._spawn(self._classify_when_heard(turn, late_final))
        elif self._pending_turn is None:
            self._record_prediction(turn, AMDReason.REUSED)
        self._prediction_changed.set()
        self._update_idle()
        return turn

    def _start_classification(self, turn: Turn, late_final: LateAMDFinal | None = None) -> None:
        self._chat_ctx.add_transcript(turn)
        self._cancel_classification()
        self._pending_turn = turn
        self._inference_deadline = time.monotonic() + self._options.inference_timeout
        request = self._chat_ctx.create_request(
            turn,
            stage=self._state,
            recommended=sorted(_fsm.RECOMMENDED[self._state]),
            previous_prediction=self._latest,
            likely_human=self._likely_human,
        )
        if self._menu_atask is not None:
            self._menu_atask.cancel()
            self._menu_atask = None
        self._classifier_atask = self._spawn(self._classify(turn, request, late_final))

    async def _classify_when_heard(self, turn: Turn, late_final: LateAMDFinal) -> None:
        late = await late_final.wait()
        if self.lifecycle is not AMDLifecycle.ACTIVE:
            return
        if turn.turn_id != self._turn_id:
            # a newer turn owns classification and replies; it must not take this turn's
            # result, and this turn must not cancel its request
            if late is not None:
                turn.transcript = dataclasses.replace(turn.transcript, amd=late)
                self._chat_ctx.add_transcript(turn)
                self._add_realtime_transcript(turn)
            return
        self._awaiting_amd_final = False
        if late is not None:
            turn.transcript = dataclasses.replace(turn.transcript, amd=late)
            if turn.prediction is None:
                self._start_classification(turn)
            else:
                # a pending result was reused for this turn; a prediction is never revised,
                # so the next turn's request covers this text
                self._chat_ctx.add_transcript(turn)
            self._add_realtime_transcript(turn)
        elif turn.prediction is None and self._pending_turn is None:
            self._record_prediction(turn, AMDReason.REUSED)
        self._prediction_changed.set()
        self._update_idle()

    def _add_realtime_transcript(self, turn: Turn) -> None:
        """A realtime model without user transcription gets the user turn from AMD."""
        activity = self._session._activity
        if (
            activity is not None
            and self._gates_replies
            and isinstance(activity.llm, llm.RealtimeModel)
            and not activity.llm.capabilities.user_transcription
            and activity.stt is None
            and turn.transcript.transcript
        ):
            message = llm.ChatMessage(
                role="user", content=[turn.transcript.transcript], transcript_confidence=0.0
            )
            activity.agent._chat_ctx.insert(message)
            self._session._conversation_item_added(message)

    def _on_agent_state_changed(self, event: AgentStateChangedEvent) -> None:
        if (
            event.new_state == "speaking"
            and self._opening is not None
            and (activity := self._session._activity) is not None
            and activity.current_speech is self._opening
        ):
            # from here on, participant speech interrupts the opening as usual
            self._opening_played = True

        self._update_idle()

    def _on_false_interruption(self, event: AgentFalseInterruptionEvent) -> None:
        # AgentSession clears its pause state after it emits this event.
        asyncio.get_running_loop().call_soon(self._update_idle)

    # endregion

    # region: classification and extraction

    def _cancel_classification(self) -> None:
        task, self._classifier_atask = self._classifier_atask, None
        self._pending_turn = None
        self._inference_deadline = None
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    def _record_prediction(
        self,
        turn: Turn,
        reason: AMDReason,
        *,
        effects: tuple[_fsm.Effect, ...] = (),
        state_changed: bool = False,
    ) -> None:
        event = AMDPredictionEvent(
            turn_id=turn.turn_id,
            category=self._category,
            stage=self._state,
            reason=reason,
            transcript=turn.transcript.transcript,
            speech_duration=turn.speech_duration,
            delay=time.monotonic() - turn.committed_at,
            inference_duration=turn.inference_duration if reason is AMDReason.PREDICTION else None,
        )
        turn.prediction = event
        if reason is not AMDReason.REUSED:
            # reused events repeat this one, so completion keeps the classified turn
            self._latest = event
        # Empty turns committed during inference reuse its result, each with its own event.
        # A non-empty commit would have cancelled this inference already.
        events = [event]
        for turn_id in range(turn.turn_id + 1, self._turn_id + 1):
            later = self._turns[turn_id]
            later.prediction = events[-1].model_copy(
                update={
                    "turn_id": later.turn_id,
                    "reason": AMDReason.REUSED,
                    "transcript": later.transcript.transcript,
                    "speech_duration": later.speech_duration,
                    "delay": time.monotonic() - later.committed_at,
                    "inference_duration": None,
                }
            )
            events.append(later.prediction)

        # Execute effects before notifying listeners, which may commit the next turn.
        for effect in effects:
            if effect is _fsm.Effect.COMPLETE:
                self._finish(AMDReason.FINISHED)
            elif effect is _fsm.Effect.EXTRACT_MENU and isinstance(self._resources.llm, llm.LLM):
                # a decision model only chooses a category; it cannot read a menu
                self._menu_atask = self._spawn(
                    self._extract_menu(turn.turn_id, turn.transcript.transcript)
                )
        if self._uncertain_turns >= self._options.max_uncertain_turns:
            self._finish(AMDReason.MAX_UNCERTAIN_TURNS)

        self._prediction_changed.set()
        self._update_idle()

        try:
            if state_changed and self._gates_replies and (activity := self._session._activity):
                activity._cancel_preemptive_generation()

            def _release_prediction(event: AMDPredictionEvent) -> None:
                self.emit("amd_prediction", event)
                self._session._on_amd_prediction(event)
                logger.info(
                    "amd prediction",
                    extra={
                        "turn_id": event.turn_id,
                        "category": event.category.value,
                        "reason": event.reason,
                        "session_id": self._session_id,
                    },
                )

            for released in events:
                _release_prediction(released.model_copy())
        except Exception as exc:
            logger.error("amd prediction handler failed", extra={"error_type": type(exc).__name__})
            self._finish(AMDReason.INTERNAL_ERROR)

    async def _classify(
        self, turn: Turn, request: AMDRequest, late_final: LateAMDFinal | None
    ) -> None:
        late = await late_final.wait() if late_final is not None else None
        if late is not None:
            turn.transcript = dataclasses.replace(turn.transcript, amd=late)
            update_transcript(self._chat_ctx, turn)
            update_transcript(request.chat_ctx, turn)
        started = time.monotonic()
        response: _inference.AMDResponse | None = None
        try:
            response = await _inference.classify(
                self._resources.llm,
                request,
                conn_options=self._session.conn_options.llm_conn_options,
            )
        except Exception as exc:
            if asyncio.current_task() is not self._classifier_atask:
                return
            if not isinstance(exc, (APIError, ValueError, asyncio.TimeoutError)):
                raise
            logger.warning(
                "amd classification failed",
                extra={"turn_id": turn.turn_id, "error_type": type(exc).__name__},
            )
        else:
            turn.inference_duration = time.monotonic() - started
        # Cancellation is best effort. Providers may return after timeout or supersession.
        if asyncio.current_task() is not self._classifier_atask or self._check_hard_timeout():
            return
        if self._inference_deadline is not None and time.monotonic() >= self._inference_deadline:
            self._timeout_inference()
            return
        self._cancel_classification()
        if response is None:
            self._forget_category()
            self._record_prediction(turn, AMDReason.INFERENCE_ERROR)
        else:

            def _accept_prediction(turn: Turn, response: _inference.AMDResponse) -> None:
                category = response.category
                if (
                    category is AMDCategory.HUMAN
                    and self._state in _fsm.LIKELY_HUMAN_STAGES
                    and not self._likely_human
                ):
                    self._likely_human = True
                    category = AMDCategory.UNCERTAIN
                elif category is not AMDCategory.UNCERTAIN:
                    self._likely_human = False
                result = _fsm.transition(self._state, category)
                effects = result.effects
                if self._returns_early(result.next_state):
                    # the customer handles this stage: no reply and no menu extraction
                    effects = (_fsm.Effect.COMPLETE,)
                state_changed = result.next_state != self._state
                if state_changed:
                    self._previous_stage = self._state
                    self._idle_deadline = None
                self._state = result.next_state
                self._category = category
                self._should_wait = category is AMDCategory.WAIT
                self._had_machine_stage |= self._state in _MACHINE_CATEGORIES
                self._inference_timeouts = 0
                self._uncertain_turns = (
                    self._uncertain_turns + 1 if category is AMDCategory.UNCERTAIN else 0
                )
                self._record_prediction(
                    turn,
                    AMDReason.PREDICTION,
                    effects=effects,
                    state_changed=state_changed,
                )

            _accept_prediction(turn, response)

    async def _extract_menu(self, turn_id: int, transcript: str) -> None:
        model = self._resources.llm
        assert isinstance(model, llm.LLM)
        started = time.monotonic()
        try:
            menu = await asyncio.wait_for(
                _inference.extract_ivr_menu(
                    model,
                    transcript,
                    conn_options=self._session.conn_options.llm_conn_options,
                ),
                _MENU_TIMEOUT,
            )
        except Exception as exc:
            logger.debug("amd menu extraction failed", extra={"error_type": type(exc).__name__})
            return
        if (
            asyncio.current_task() is not self._menu_atask
            or self.lifecycle is AMDLifecycle.FINISHED
            or not (menu.menu or menu.options)
        ):
            return
        self.emit(
            "amd_menu_observed",
            AMDMenuObservedEvent(
                session_id=self._session_id,
                turn_id=turn_id,
                menu=menu.menu,
                options=menu.options,
                extraction_duration=time.monotonic() - started,
            ),
        )

    # endregion

    # region: reply controls and hooks

    async def _should_reply(self, turn_id: int, chat_ctx: llm.ChatContext) -> ReplyDecision:
        """Wait for the turn's prediction, then add stage instructions when a reply is allowed.

        Generation starts at once. Playback waits until the machine silence hold ends.
        """
        if turn_id in self._turns:
            # wait for the prediction for the given turn
            while (
                turn_id == self._turn_id
                and self.lifecycle is not AMDLifecycle.FINISHED
                and self._turns[turn_id].prediction is None
            ):
                self._prediction_changed.clear()
                await self._prediction_changed.wait()

            if (
                self.lifecycle is not AMDLifecycle.FINISHED
                and self._session.current_agent is not self._resources.agent
            ):
                self._finish(AMDReason.AGENT_CHANGED)
                return ReplyDecision(allow=False)
        if self.lifecycle is AMDLifecycle.FINISHED and self._forbids_reply:
            return ReplyDecision(allow=False)
        if turn_id not in self._turns:
            return ReplyDecision(allow=True)
        if turn_id != self._turn_id:
            return ReplyDecision(allow=False)
        if self._hard_deadline is not None and time.monotonic() >= self._hard_deadline:
            self._finish(AMDReason.TIMEOUT)
        reply_decision = self._authorize_reply(turn_id)
        if not reply_decision.allow:
            return reply_decision
        if reply_decision.instructions_for is not None:
            self._add_instructions(chat_ctx, reply_decision.instructions_for, turn_id)
        if (
            turn_id in self._turns
            and self.lifecycle is AMDLifecycle.ACTIVE
            and (activity := self._session._activity)
        ):
            if self._reply_held_at(time.monotonic()):
                self._held_turn_id = turn_id
            else:
                activity._resume_authorization()
        return reply_decision

    def _authorize_reply(self, turn_id: int) -> ReplyDecision:
        category = self._state
        if self._should_wait:
            return ReplyDecision(allow=False)
        if self.lifecycle is AMDLifecycle.FINISHED:
            human_after_machine = (
                category is AMDCategory.HUMAN
                and self._had_machine_stage
                and self._instructions[AMDCategory.HUMAN] is not None
            )
            return ReplyDecision(
                allow=not self._forbids_reply,
                instructions_for=AMDCategory.HUMAN if human_after_machine else None,
            )
        if self._turns[turn_id].prediction is None:
            return ReplyDecision(allow=False)
        if self._likely_human:
            # possibly a person: reply without the stage's instructions
            return ReplyDecision(allow=True)
        if category is AMDCategory.MACHINE_VM:
            if (
                self._voicemail_message_played
                or self._voicemail_handle is not None
                or self._voicemail_turn_id is not None
            ):
                return ReplyDecision(allow=False)
            self._voicemail_turn_id = turn_id
            return ReplyDecision(allow=True, instructions_for=category, track_voicemail=True)
        return ReplyDecision(
            allow=True, instructions_for=None if category is AMDCategory.UNCERTAIN else category
        )

    @property
    def _forbids_reply(self) -> bool:
        """Whether the call is unavailable or in a stage the customer handles."""
        return self._state is AMDCategory.MACHINE_UNAVAILABLE or self._returns_early(self._state)

    def _returns_early(self, stage: AMDCategory) -> bool:
        """Whether entering this machine stage completes AMD: its instructions are None."""
        return stage in _REPLY_STAGES and self._instructions[stage] is None

    def _get_instructions(self, stage: AMDCategory) -> str:
        content = self._instructions[stage]
        assert content is not None
        if stage is AMDCategory.MACHINE_IVR and self._voicemail_message_played:
            content += "\nThe voicemail message already played locally."
        return content

    def _add_instructions(
        self, chat_ctx: llm.ChatContext, stage: AMDCategory, turn_id: int
    ) -> None:
        chat_ctx.add_message(
            id=f"{self._control_prefix}{turn_id}",
            role="user",
            content=self._get_instructions(stage),
            extra={"amd_run": self._session_id, "amd_stage": self._state.value},
        )

    def _on_reply_generation(
        self, tools: list[llm.Tool | llm.Toolset]
    ) -> list[llm.Tool | llm.Toolset]:
        if self.lifecycle is AMDLifecycle.ACTIVE and self._state == AMDCategory.MACHINE_IVR:
            from ...beta.tools.send_dtmf import send_dtmf_events

            if not any(tool.id == send_dtmf_events.id for tool in tools):
                return [*tools, send_dtmf_events]
        return tools

    def _reply_held_at(self, now: float) -> bool:
        if (
            self.lifecycle is not AMDLifecycle.ACTIVE
            or not self._turn_id
            or self._options.machine_silence_threshold == 0
        ):
            return False
        prediction = self._turns[self._turn_id].prediction
        return (
            prediction is not None
            and not self._should_wait
            and self._state in _MACHINE_CATEGORIES
            and (
                self._session.user_state == "speaking"
                or self._speech_ended_at is None
                or now < self._speech_ended_at + self._options.machine_silence_threshold
            )
        )

    # endregion

    # region: opening

    def _start_opening(self) -> None:
        """Let the agent speak first, before AMD allows any other reply."""
        if self._opening_text is None and self._opening_instructions is None:
            return
        if self._session.user_state == "speaking":
            logger.debug("amd opening skipped: the participant spoke first")
            return
        # _on_speech_created marks the handle before its speech task starts, so the reply
        # hold does not apply to it, even with an eager task factory
        self._starting_opening = True
        try:
            if self._opening_text is not None:
                handle = self._session._say(self._opening_text, allow_interruptions=True)
            else:
                assert self._opening_instructions is not None
                handle = self._session._generate_reply(
                    instructions=self._opening_instructions,
                    tool_choice="none",
                    allow_interruptions=True,
                )
        except Exception as exc:
            logger.warning("amd opening failed", extra={"error_type": type(exc).__name__})
            return
        finally:
            self._starting_opening = False
        self._opening = handle
        handle.add_done_callback(self._on_opening_done)

    def _on_opening_done(self, handle: SpeechHandle) -> None:
        # a handle keeps its done callbacks, which would keep AMD reachable
        handle.remove_done_callback(self._on_opening_done)
        if handle is self._opening:
            self._opening = None

    # endregion

    # region: track voicemail speech handle

    def _track_voicemail(self, turn_id: int, handle: SpeechHandle) -> None:
        if self.lifecycle is not AMDLifecycle.ACTIVE or self._voicemail_turn_id != turn_id:
            return
        self._voicemail_turn_id = None
        if self._voicemail_handle is not None:
            self._voicemail_handle.remove_done_callback(self._on_voicemail_done)
        self._voicemail_handle = handle
        output = self._session.output.audio
        self._voicemail_audio_start = output.captured_playout_segments if output else 0
        handle.add_done_callback(self._on_voicemail_done)

    def _on_voicemail_done(self, handle: SpeechHandle) -> None:
        if handle is not self._voicemail_handle:
            return
        handle.remove_done_callback(self._on_voicemail_done)
        self._voicemail_handle = None
        if (
            self.lifecycle is AMDLifecycle.FINISHED
            or handle.interrupted
            or handle.exception() is not None
            # a TTS failure cuts the message short without interrupting the handle
            or any(
                isinstance(item, llm.ChatMessage) and item.role == "assistant" and item.interrupted
                for item in handle.chat_items
            )
        ):
            return
        output = self._session.output.audio
        if output and output.captured_playout_segments > self._voicemail_audio_start:
            self._voicemail_message_played = True
            if self._state is AMDCategory.MACHINE_VM:
                self._idle_deadline = None
        self._update_idle()

    def _on_speech_created(self, event: SpeechCreatedEvent) -> None:
        if self.lifecycle is AMDLifecycle.FINISHED:
            return
        if self._starting_opening:
            event.speech_handle._bypass_authorization_pause = True
        handle = event.speech_handle
        self._speeches.add(handle)
        self._watch_reply(handle)
        handle.add_done_callback(self._on_speech_done)
        self._update_idle()

    def _on_speech_done(self, handle: SpeechHandle) -> None:
        handle.remove_done_callback(self._on_speech_done)
        self._speeches.discard(handle)
        self._update_idle()

    def _watch_reply(self, handle: SpeechHandle) -> None:
        """Add the speech's reply to the classifier history when the session records it."""
        if handle.done() or handle in self._item_callbacks:
            return
        # a turn reply replaces this value when AMD authorizes it
        self._reply_words[handle] = self._shows_agent_words
        callback = functools.partial(self._on_speech_item_added, handle)
        self._item_callbacks[handle] = callback
        handle._add_item_added_callback(callback)
        handle.add_done_callback(self._on_reply_done)

    def _on_reply_done(self, handle: SpeechHandle) -> None:
        handle.remove_done_callback(self._on_reply_done)
        self._reply_words.pop(handle, None)
        if (callback := self._item_callbacks.pop(handle, None)) is not None:
            handle._remove_item_added_callback(callback)

    # endregion

    # region: timeouts and deadlines

    def _check_hard_timeout(self) -> bool:
        if self._hard_deadline is not None and time.monotonic() >= self._hard_deadline:
            self._finish(AMDReason.TIMEOUT)
            return True
        return False

    def _timeout_inference(self) -> None:
        turn = self._pending_turn
        self._cancel_classification()
        if turn is not None:
            self._inference_timeouts += 1
            self._forget_category()
            self._record_prediction(turn, AMDReason.INFERENCE_TIMEOUT)

    def _forget_category(self) -> None:
        # A turn without a prediction is unknown, not a repeat of the previous one: a
        # carried-over wait would block every reply, even to a person who picks up.
        self._category = AMDCategory.UNCERTAIN
        self._should_wait = False

    def _update_idle(self) -> None:
        if self.lifecycle is not AMDLifecycle.ACTIVE or self._check_hard_timeout():
            return
        now = time.monotonic()
        reply_held = self._reply_held_at(now)
        activity = self._session._activity
        if self._held_turn_id is not None and not reply_held:
            self._held_turn_id = self._held_reply = None
            if activity is not None:
                activity._resume_authorization()
        if (
            self._inference_timeouts >= self._options.max_inference_timeouts
            and self._pending_turn is None
            and not reply_held
        ):
            self._finish(AMDReason.INFERENCE_TIMEOUT)
            return
        recognition = activity._audio_recognition if activity is not None else None
        endpointing = recognition._end_of_turn_task if recognition is not None else None
        busy = (
            self._pending_turn is not None
            or (
                self._should_wait
                and (
                    self._awaiting_amd_final or (endpointing is not None and not endpointing.done())
                )
            )
            or reply_held
            or self._session.user_state == "speaking"
            or bool(self._speeches)
            or activity is None
            or activity._is_agent_busy
        )
        if busy:
            self._idle_deadline = None
        elif self._idle_deadline is None:
            timeout: float | None = self._options.idle_timeout
            if self._should_wait:
                timeout = self._options.wait_timeout
            elif self._state is AMDCategory.MACHINE_VM:
                timeout = self._options.voicemail_idle_timeout
            if timeout is not None:
                self._idle_deadline = now + timeout
        self._arm_timer(now=now)

    def _deadline_at(self, now: float) -> float | None:
        silence_deadline = None
        if self._reply_held_at(now) and self._speech_ended_at is not None:
            silence_deadline = self._speech_ended_at + self._options.machine_silence_threshold

        return min(
            (
                at
                for at in (
                    self._hard_deadline,
                    self._inference_deadline,
                    self._idle_deadline,
                    silence_deadline,
                )
                if at is not None
            ),
            default=None,
        )

    def _arm_timer(self, *, now: float | None = None) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if (at := self._deadline_at(now if now is not None else time.monotonic())) is not None:

            def _on_deadline() -> None:
                if self.lifecycle is not AMDLifecycle.ACTIVE or self._check_hard_timeout():
                    return
                now = time.monotonic()
                if self._inference_deadline is not None and now >= self._inference_deadline:
                    self._timeout_inference()
                elif self._idle_deadline is not None and now >= self._idle_deadline:
                    self._finish(
                        AMDReason.WAIT_TIMEOUT if self._should_wait else AMDReason.IDLE_TIMEOUT
                    )
                self._prediction_changed.set()
                self._update_idle()

            self._timer = asyncio.get_running_loop().call_later(
                max(0, at - time.monotonic()), _on_deadline
            )

    # endregion

    # region: settle and clean up

    def _finish(self, reason: AMDReason) -> None:
        if self.lifecycle is AMDLifecycle.FINISHED:
            return
        self._lifecycle = AMDLifecycle.FINISHED
        self._completion_reason = reason
        self._hard_deadline = None
        self._idle_deadline = None
        self._cancel_classification()
        self._prediction_changed.set()
        self._arm_timer()
        for emitter, event, handler in self._subscriptions:
            emitter.off(event, handler)
        for speech in self._speeches:
            speech.remove_done_callback(self._on_speech_done)
        self._reply_words.clear()
        for speech, callback in self._item_callbacks.items():
            speech._remove_item_added_callback(callback)
            speech.remove_done_callback(self._on_reply_done)
        self._item_callbacks.clear()
        if self._voicemail_handle is not None:
            self._voicemail_handle.remove_done_callback(self._on_voicemail_done)
            self._voicemail_handle = None
        if self._session._amd is self:
            self._session._amd = None
            if self._session._turn_hooks is self._turn_hooks:
                self._session._turn_hooks = None
            if self._gates_replies:
                self._session.options.interruption["enabled"] = (
                    self._resources.session_allow_interruptions
                )
                self._resources.agent._allow_interruptions = (
                    self._resources.agent_allow_interruptions
                )
                if activity := self._session._activity:
                    if self._forbids_reply:
                        activity._cancel_pending_speeches()
                    else:
                        activity._cancel_preemptive_generation()
                    activity._resume_authorization()
        self._finish_atask = asyncio.create_task(self._cleanup())

    def _completion(self) -> AMDCompletedEvent:
        if self.lifecycle is not AMDLifecycle.FINISHED:
            raise RuntimeError("AMD has not completed")
        category = self._state
        if (
            self._voicemail_message_played
            and category is AMDCategory.MACHINE_UNAVAILABLE
            and self._previous_stage is not None
        ):
            # the box's goodbye after the message ends the box, not an unreachable call
            category = self._previous_stage
        return AMDCompletedEvent(
            category=category,
            reason=self._completion_reason,
            voicemail_message_played=self._voicemail_message_played,
            last_prediction=self._latest,
        )

    async def _close_resources(self) -> None:
        close_tasks = [self._run.stt.aclose()] if self._run is not None else []
        if self._owns_stt and self._stt is not None:
            close_tasks.append(self._stt.aclose())
        if self._owns_llm and self._llm is not None:
            close_tasks.append(self._llm.aclose())
        for error in await asyncio.gather(*close_tasks, return_exceptions=True):
            if isinstance(error, BaseException):
                logger.warning(
                    "amd resource cleanup failed", extra={"error_type": type(error).__name__}
                )

    async def _cleanup(self) -> None:
        try:
            await aio.cancel_and_wait(*self._tasks)
            await self._close_resources()
        finally:
            result = self._completion()
            self._resources.completion.set_result(result)
            self._session._on_amd_completed(result)
            try:
                self.emit("amd_completed", result)
            except Exception:
                # the run is over; a failing listener must not fail cleanup or session close
                logger.exception("amd_completed listener failed")

    # endregion

    # region: utilities

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        """Run a background task that cleanup cancels and that ends the run if it fails."""
        try:
            task = asyncio.create_task(coro)
        except BaseException:
            coro.close()
            raise
        self._tasks.add(task)
        task.add_done_callback(self._on_task_done)
        return task

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("amd task failed", extra={"error_type": type(error).__name__})
            self._finish(AMDReason.INTERNAL_ERROR)

    # endregion
