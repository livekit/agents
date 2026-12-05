from ..log import logger
from ..types import NOT_GIVEN, NotGivenOr
from ..utils import is_given
from ..utils.exp_filter import ExpFilter
from .turn import EndpointingOptions

_AGENT_SPEECH_LEADING_SILENCE_GRACE_PERIOD = 0.25  # seconds


class BaseEndpointing:
    def __init__(self, min_delay: float, max_delay: float):
        self._min_delay = min_delay
        self._max_delay = max_delay
        self._overlapping = False

    def update_options(
        self, *, min_delay: NotGivenOr[float] = NOT_GIVEN, max_delay: NotGivenOr[float] = NOT_GIVEN
    ) -> None:
        if is_given(min_delay):
            self._min_delay = min_delay
        if is_given(max_delay):
            self._max_delay = max_delay

    @property
    def min_delay(self) -> float:
        return self._min_delay

    @property
    def max_delay(self) -> float:
        return self._max_delay

    @property
    def overlapping(self) -> bool:
        return self._overlapping

    def on_start_of_speech(self, started_at: float, overlapping: bool = False) -> None:
        self._overlapping = overlapping

    def on_end_of_speech(self, ended_at: float, interruption: NotGivenOr[bool] = NOT_GIVEN) -> None:
        self._overlapping = False

    def on_start_of_agent_speech(self, started_at: float) -> None:
        pass

    def on_end_of_agent_speech(self, ended_at: float) -> None:
        pass


class DynamicEndpointing(BaseEndpointing):
    def __init__(self, min_delay: float, max_delay: float, alpha: float = 0.9):
        """
        Dynamically adjust the endpointing delay based on the speech activity.

        Args:
            min_delay: Minimum delay in seconds (the learned floor).
            max_delay: Maximum delay in seconds (a fixed ceiling).
            alpha: Exponential moving average coefficient. The higher the value, the more weight is given to the history. Defaults to 0.9.

        ``min_delay`` is learned from the user's pausing behavior so we don't cut
        off a user who pauses mid-turn. It adapts from the following pauses:

        1. Pauses between utterances:

        [utterance] [pause] [utterance] [pause] [utterance] (<- min delay should cover this)

        2. Pauses between an utterance and next immediate interruption:

        [utterance] [   pause   ] [immediate interruption] (<- this should be a false EOT, and min delay should cover this)
                        [agent speech interrupted]

        ``max_delay`` is a fixed ceiling, not learned. There is no natural "lower" max_delay to observe
        in a session. It only clamps the learned ``min_delay`` from above."""

        super().__init__(min_delay=min_delay, max_delay=max_delay)

        self._utterance_pause = ExpFilter(
            alpha=alpha, initial=min_delay, min_val=min_delay, max_val=max_delay
        )

        self._utterance_started_at: float | None = None
        self._utterance_ended_at: float | None = None
        self._agent_speech_started_at: float | None = None
        self._agent_speech_ended_at: float | None = None
        self._agent_speaking = False
        self._speaking = False

    @property
    def min_delay(self) -> float:
        return min(
            self._utterance_pause.value
            if self._utterance_pause.value is not None
            else self._min_delay,
            self.max_delay,
        )

    @property
    def between_utterance_delay(self) -> float:
        if self._utterance_ended_at is None:
            return 0.0
        if self._utterance_started_at is None:
            return 0.0

        return max(0, self._utterance_started_at - self._utterance_ended_at)

    @property
    def between_turn_delay(self) -> float:
        if self._agent_speech_started_at is None:
            return 0.0
        if self._utterance_ended_at is None:
            return 0.0

        return max(0, self._agent_speech_started_at - self._utterance_ended_at)

    @property
    def immediate_interruption_delay(self) -> tuple[float, float]:
        """
        Returns the two pauses in the following case:
        [utterance] [first val][second val] [immediate interruption]
                               [agent speech interrupted]
        """
        if self._utterance_started_at is None:
            return 0.0, 0.0
        if self._agent_speech_started_at is None:
            return 0.0, 0.0

        return (
            self.between_turn_delay,
            abs(self.between_utterance_delay - self.between_turn_delay),
        )

    def on_start_of_agent_speech(self, started_at: float) -> None:
        # Agent speech started before the current user utterance ended, so the stored
        # end still belongs to the previous utterance. Move it just before agent speech
        # to exclude this overlap from dynamic endpointing statistics.
        if (
            not self._agent_speaking
            and self._speaking
            and self._utterance_started_at is not None
            and self._utterance_ended_at is not None
            and self._utterance_ended_at < self._utterance_started_at
        ):
            self._utterance_ended_at = started_at - 1e-3
            logger.trace(
                "utterance ended at adjusted: %s",
                self._utterance_ended_at,
            )

        self._agent_speech_started_at = started_at
        self._agent_speech_ended_at = None
        self._agent_speaking = True
        self._overlapping = self._speaking

    def on_end_of_agent_speech(self, ended_at: float) -> None:
        # Keep the agent speech timestamps until the next user utterance ends so
        # the pause across an agent turn is not learned as an intra-user pause.
        if self._agent_speaking:
            self._agent_speech_ended_at = ended_at
        self._agent_speaking = False
        self._overlapping = False

    def on_start_of_speech(self, started_at: float, overlapping: bool = False) -> None:
        if self._overlapping:
            # duplicate calls from _interrupt_by_audio_activity and on_start_of_speech
            return

        self._utterance_started_at = started_at
        self._overlapping = overlapping
        self._speaking = True

    def on_end_of_speech(self, ended_at: float, interruption: NotGivenOr[bool] = NOT_GIVEN) -> None:
        if is_given(interruption) and not interruption and self._overlapping:
            # If user speech started within _AGENT_SPEECH_LEADING_SILENCE_GRACE_PERIOD of agent speech,
            # don't skip — TTS leading silence can cause the agent speech timestamp
            # to precede actual audible audio, making this look like a backchannel
            # when it's really the user speaking before hearing the agent.
            if (
                self._utterance_started_at is not None
                and self._agent_speech_started_at is not None
                and abs(self._utterance_started_at - self._agent_speech_started_at)
                < _AGENT_SPEECH_LEADING_SILENCE_GRACE_PERIOD
            ):
                logger.trace(
                    "overriding non-interruption verdict: user speech started within %.3fs of "
                    "agent speech "
                    "(within grace period of %.3fs)",
                    abs(self._utterance_started_at - self._agent_speech_started_at),
                    _AGENT_SPEECH_LEADING_SILENCE_GRACE_PERIOD,
                )
            else:
                # skip update for a confirmed non-interruption, such as a backchannel
                self._overlapping = False
                self._speaking = False
                self._utterance_started_at = None
                self._utterance_ended_at = None
                return

        if self._overlapping or (
            self._agent_speech_started_at is not None and self._agent_speech_ended_at is None
        ):  # this is an interruption (agent is still speaking)
            # If this is an immediate interruption, update the min delay (case 2)
            turn_delay, interruption_delay = self.immediate_interruption_delay
            if (
                (0 < interruption_delay <= self.min_delay)
                and (0 < turn_delay <= self.max_delay)
                and (pause := self.between_utterance_delay) > 0
                and pause <= self.max_delay
            ):
                prev_val = self.min_delay
                self._utterance_pause.apply(1.0, pause)
                logger.debug(
                    "min endpointing delay updated: %s -> %s",
                    prev_val,
                    self.min_delay,
                    extra={
                        "reason": "immediate interruption",
                        "pause": pause,
                        "interruption_delay": interruption_delay,
                        "turn_delay": turn_delay,
                        "max_delay": self.max_delay,
                        "min_delay": self.min_delay,
                    },
                )

        else:
            # Only learn an intra-user pause when no agent turn occurred between utterances
            # and the pause does not exceed max_delay (longer pauses are separate turns,
            # not mid-turn hesitations, and learning them would artificially inflate min_delay).
            if (
                (pause := self.between_utterance_delay) > 0
                and pause <= self.max_delay
                and self._agent_speech_ended_at is None
                and self._agent_speech_started_at is None
            ):
                prev_val = self.min_delay
                self._utterance_pause.apply(1.0, pause)
                logger.debug(
                    "min endpointing delay updated: %s -> %s",
                    prev_val,
                    self.min_delay,
                    extra={
                        "reason": "pause between utterances",
                        "pause": pause,
                        "max_delay": self.max_delay,
                        "min_delay": self.min_delay,
                    },
                )

        self._utterance_ended_at = ended_at
        # Preserve an active agent interval until its end is recorded.
        if not self._agent_speaking:
            self._agent_speech_started_at = None
            self._agent_speech_ended_at = None
        self._speaking = False
        self._overlapping = False

    def update_options(
        self,
        *,
        min_delay: NotGivenOr[float] = NOT_GIVEN,
        max_delay: NotGivenOr[float] = NOT_GIVEN,
        alpha: NotGivenOr[float] = NOT_GIVEN,
    ) -> None:
        if is_given(min_delay):
            self._min_delay = min_delay
            self._utterance_pause.reset(initial=self._min_delay, min_val=self._min_delay)

        if is_given(max_delay):
            self._max_delay = max_delay
            self._utterance_pause.reset(max_val=self._max_delay)

        if is_given(alpha):
            self._utterance_pause.reset(alpha=alpha)


def learned_delay(endpointing: BaseEndpointing) -> float | None:
    """The pause ``endpointing`` has learned from the user, or None if it does not learn one."""
    if isinstance(endpointing, DynamicEndpointing):
        return endpointing._utterance_pause.value
    return None


def inherit_learned_delay(new: BaseEndpointing, learned: float | None) -> None:
    """Seed ``new`` with a pause learned from the user earlier in the session.

    Used on agent handoff: every activity talks to the same user, so the pause learned by an
    earlier agent's ``DynamicEndpointing`` should not reset to the configured floor, even when
    an agent with fixed endpointing ran in between. The learned value is clamped to the bounds
    of ``new``. Nothing changes unless ``new`` uses dynamic endpointing.
    """
    if learned is None or not isinstance(new, DynamicEndpointing):
        return

    new._utterance_pause.reset(initial=min(max(learned, new._min_delay), new._max_delay))


def update_endpointing(current: BaseEndpointing, options: EndpointingOptions) -> BaseEndpointing:
    """Apply ``options`` to the endpointing in use, keeping what it has learned when possible.

    When ``current`` is a ``DynamicEndpointing`` and the mode stays dynamic, the options are
    applied in place through ``DynamicEndpointing.update_options``, so changing only
    ``max_delay`` or ``alpha`` keeps the learned pause. Changing ``min_delay`` still resets the
    learned value to the new floor, as ``update_options`` does. Otherwise a new endpointing is
    created from ``options``.
    """
    if options.get("mode", "fixed") == "dynamic" and type(current) is DynamicEndpointing:
        current.update_options(
            min_delay=options["min_delay"]
            if options["min_delay"] != current._min_delay
            else NOT_GIVEN,
            max_delay=options["max_delay"],
            alpha=options["alpha"],
        )
        return current

    return create_endpointing(options)


def create_endpointing(options: EndpointingOptions) -> BaseEndpointing:
    match options.get("mode", "fixed"):
        case "dynamic":
            return DynamicEndpointing(
                min_delay=options["min_delay"],
                max_delay=options["max_delay"],
                alpha=options["alpha"],
            )
        case _:
            return BaseEndpointing(
                min_delay=options["min_delay"],
                max_delay=options["max_delay"],
            )
