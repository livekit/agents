from __future__ import annotations

import asyncio
from types import TracebackType
from typing import TYPE_CHECKING, Literal

from .. import _core, inference
from .._generated import public_voice_amd as _public
from .._generated.amd import DEFAULT_LLM_MODEL, DEFAULT_STT_MODEL, AMDConfig, AMDPredictionEvent
from .._generated.public_voice_amd import *  # noqa: F403
from ..inference import default_api_key, default_api_secret
from ..job import _server_credentials
from ..llm import LLM as _LLM, DecisionModel
from ..llm.tool_context import function_tool
from ..log import logger
from ..stt import STT as _STT
from ..types import NOT_GIVEN, NotGivenOr
from ..utils import EventEmitter, is_given

if TYPE_CHECKING:
    from ..inference import LLMModels
    from .agent_session import VoiceSession

__all__ = [
    "AMD",
    "AMDPredictionEvent",
]
__all__ += _public.__all__

# the classifier's tools are only handed to the LLM for their schemas; they are never executed


@function_tool
async def save_prediction(label: AMDCategory) -> None:
    """Save the prediction to the verdict."""


@function_tool
async def postpone_termination(seconds: float) -> str:
    """Postpone the termination of the classification task.
    Use when the transcript is ambiguous and more audio is expected.

    Args:
        seconds: Additional seconds to wait (max 10).
    """
    return ""


CLASSIFIER_TOOLS = [save_prediction, postpone_termination]


class AMD(EventEmitter[Literal["amd_prediction"]]):
    """Answering Machine Detection (AMD).

    Detects whether an outbound call is answered by a human or a machine, classifying the
    greeting as ``human``, ``machine-ivr``, ``machine-vm``, ``machine-unavailable`` or
    ``uncertain``.

    Start AMD before creating the SIP participant so no audio is missed::

        async with AMD(session, llm="openai/gpt-4.1-mini") as detector:
            await ctx.api.sip.create_sip_participant(...)  # wait_until_answered=True
            result = await detector.execute()

    Args:
        session: The :class:`VoiceSession` to wire AMD to.
        llm: LLM used for greeting classification, an :class:`LLM` or an inference model
            string. When omitted, the gateway's default model with LiveKit Cloud credentials,
            else the session's LLM. ``None`` always reuses the session's LLM.
        stt: STT of AMD's own, an :class:`STT` or an inference model string. When omitted, the
            gateway's default model with LiveKit Cloud credentials, else the session's
            transcripts. ``None`` always reuses the session's transcripts.
        interrupt_on_machine: Interrupt the agent's speech when a machine is detected.
        ivr_detection: Start IVR navigation on a ``machine-ivr`` verdict.
        participant_identity: Listen only to this participant's audio track.
        suppress_compatibility_warning: Do not warn about models AMD was not evaluated with.
        detection_options: Overrides of the timing thresholds and the classification prompt.
        wait_until_finished: Once speech was heard, wait for the greeting to end rather than
            emit at ``timeout``.
    """

    def __init__(
        self,
        session: VoiceSession,
        *,
        llm: NotGivenOr[_LLM | LLMModels | str | None] = NOT_GIVEN,
        stt: NotGivenOr[_STT | str | None] = NOT_GIVEN,
        interrupt_on_machine: bool = True,
        ivr_detection: bool = True,
        participant_identity: NotGivenOr[str] = NOT_GIVEN,
        suppress_compatibility_warning: bool = False,
        detection_options: NotGivenOr[DetectionOptions] = NOT_GIVEN,
        wait_until_finished: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(llm, DecisionModel):
            raise TypeError("AMD does not yet support DecisionModel. Pass an LLM or model string.")
        if not is_given(llm) or not is_given(stt):
            auto_select = _core.amd_auto_select_models(
                _server_credentials()[0],
                default_api_key(None),
                default_api_secret(None),
            )
            if not is_given(llm):
                llm = DEFAULT_LLM_MODEL if auto_select else None
            if not is_given(stt):
                stt = DEFAULT_STT_MODEL if auto_select else None

        self._llm_config: _LLM | str | None = llm
        self._session = session
        self._interrupt_on_machine = interrupt_on_machine
        self._ivr_detection = ivr_detection
        self._wait_until_finished = wait_until_finished
        self._suppress_compatibility_warning = suppress_compatibility_warning
        self._participant_identity = participant_identity or None
        self._stt: _STT | None = inference.STT(stt) if isinstance(stt, str) else stt
        self._detection_options: DetectionOptions = (
            detection_options if is_given(detection_options) else {}
        )

        self._attached = False
        self._result: AMDPredictionEvent | None = None
        self._verdict_ready = asyncio.Event()

        if not suppress_compatibility_warning and self._stt is not None:
            _warn_if_not_evaluated(self._stt.model, "stt")

    @property
    def enabled(self) -> bool:
        return self._attached

    @property
    def pending(self) -> bool:
        return self._attached and self._result is None

    @property
    def started(self) -> bool:
        return self._attached and self._session._running.amd_listening()

    async def execute(self) -> AMDPredictionEvent:
        """Wait for the verdict and return it.

        Speech playout is held until the verdict; on a machine the agent is interrupted
        (``interrupt_on_machine``). A ``machine-ivr`` verdict starts IVR navigation first
        (``ivr_detection``).
        """
        ready = self._verdict_ready
        if self._attached:
            await ready.wait()

        if ready is not self._verdict_ready or not self._result:
            raise RuntimeError("amd closed before a result was available")

        result = self._result
        if not self._attached:
            # The session may already have a different detector.
            return result
        if result.category == AMDCategory.MACHINE_IVR and self._ivr_detection:
            await self._session._start_ivr_detection(transcript=result.transcript)
        await self._session._running.amd_execute()
        return result

    async def __aenter__(self) -> AMD:
        if self._attached:
            logger.warning("AMD already running, skipping")
            return self

        session = self._session
        llm = self._resolve_llm()
        if llm is None:
            raise ValueError(
                "AMD classifier could not be resolved, please provide a compatible model"
            )
        if session.options["ivr_detection"]:
            logger.warning("session level ivr_detection will be disabled when AMD is used")

        provided = self._detection_options
        config: AMDConfig = {
            "detection": provided,
            "max_endpointing_delay": _core.amd_resolve_max_endpointing_delay(
                provided.get("max_endpointing_delay"), session.options["endpointing"]["max_delay"]
            ),
            "source": "amd_stt" if self._stt is not None else "stt",
            "wait_until_finished": self._wait_until_finished,
            "interrupt_on_machine": self._interrupt_on_machine,
            "ivr_detection": self._ivr_detection,
        }
        accepted = session._running.attach_amd(
            config,
            llm,
            tools=CLASSIFIER_TOOLS,
            stt=self._stt,
            participant_identity=self._participant_identity,
        )
        if not accepted:
            logger.warning("AMD already running, skipping")
            return self
        self._verdict_ready = asyncio.Event()
        self._attached = True
        self._result = None
        session._amd = self
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if not self._attached:
            return
        ready = self._verdict_ready
        try:
            await self._session._running.amd_close()
        finally:
            if ready is self._verdict_ready:
                self._release()

    def _release(self) -> None:
        """Detached, with no verdict if none came: ``execute()`` stops waiting."""
        self._attached = False
        self._verdict_ready.set()
        if self._session._amd is self:
            self._session._amd = None

    def _on_prediction(self, result: AMDPredictionEvent) -> None:
        self._result = result
        logger.info(
            "amd prediction",
            extra={
                "category": result.category.value,
                "reason": result.reason,
                "speech_duration": result.speech_duration.total_seconds(),
                "delay": result.delay.total_seconds(),
                "lk.pii.transcript": result.transcript,
            },
        )
        self._verdict_ready.set()
        self.emit("amd_prediction", result)

    def _resolve_llm(self) -> _LLM | None:
        llm: _LLM | None = None
        if isinstance(self._llm_config, str):
            llm = inference.LLM(self._llm_config)
        elif isinstance(self._llm_config, _LLM):
            llm = self._llm_config
        elif isinstance(self._session.llm, _LLM):
            llm = self._session.llm
        if not self._suppress_compatibility_warning and llm is not None:
            _warn_if_not_evaluated(llm.model, "llm")
        return llm


def _warn_if_not_evaluated(model: str | None, kind: str) -> None:
    if model and not _core.amd_is_evaluated_model(model, kind):
        logger.warning(
            "%s model %s hasn't been evaluated with our benchmark, it might not be compatible "
            "with amd. Set `suppress_compatibility_warning=True` to silence this warning.",
            kind,
            model,
        )
