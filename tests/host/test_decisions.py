from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Literal

import pytest
from pydantic import TypeAdapter, ValidationError

from livekit import rtc
from livekit.agents import APIConnectionError, APIError, APIStatusError, APITimeoutError, _core
from livekit.agents.llm import (
    AgentConfigUpdate,
    AgentHandoff,
    ChatContext,
    ChatMessage,
    DecisionModelFallbackAdapter,
    FunctionCall,
    FunctionCallOutput,
    ImageContent,
    decisions,
)
from livekit.agents.llm.decisions import (
    ChoiceResult,
    DecisionResponse,
    ProbabilityResult,
    ScoreResult,
    _format_transcript,
)
from livekit.agents.metrics import AgentMetrics, DecisionMetrics
from livekit.agents.types import APIConnectOptions
from tests.fakes import until

QUESTIONS: dict[str, decisions.Decision] = {
    "human": decisions.Probability("The caller wants a human."),
    "intent": decisions.Choice("Intent?", options={"booking": "Reservation", "other": "Other"}),
    "frustration": decisions.Score("Frustration?", levels=["Calm", "Annoyed", "Angry"]),
}


def valid_results() -> dict[str, decisions.DecisionResult]:
    return {
        "human": ProbabilityResult(value=0.9),
        "intent": ChoiceResult(value="booking", probabilities={"booking": 0.8, "other": 0.2}),
        "frustration": ScoreResult(
            value=1.4,
            probabilities={0: 0.1, 1: 0.4, 2: 0.5},
            levels=["Calm", "Annoyed", "Angry"],
        ),
    }


class StaticModel(decisions.DecisionModel):
    """Returns queued responses or raises queued errors, one per request."""

    def __init__(
        self,
        *outcomes: DecisionResponse | Exception,
        kinds: list[decisions.DecisionKind] | None = None,
    ) -> None:
        super().__init__(
            capabilities=decisions.DecisionCapabilities(
                decision_kinds=kinds or ["probability", "choice", "score"]
            )
        )
        self.outcomes = list(outcomes)
        self.requests: list[tuple[str, Mapping[str, decisions.Decision]]] = []
        self.headers: list[Mapping[str, str]] = []
        self.options: list[APIConnectOptions] = []

    @property
    def model(self) -> str:
        return "configured-model"

    @property
    def provider(self) -> str:
        return "test-provider"

    async def _evaluate_impl(
        self,
        *,
        input: str,
        decisions: Mapping[str, decisions.Decision],
        conn_options: APIConnectOptions,
        extra_headers: Mapping[str, str],
        audio: rtc.AudioFrame | None = None,
    ) -> DecisionResponse:
        self.requests.append((input, decisions))
        self.headers.append(extra_headers)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome.model_copy(deep=True)


class HangingModel(StaticModel):
    def __init__(self) -> None:
        super().__init__()
        self.cancelled = asyncio.Queue[bool]()

    async def _evaluate_impl(self, **kwargs) -> DecisionResponse:  # type: ignore[override]
        self.requests.append((kwargs["input"], kwargs["decisions"]))
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.put_nowait(True)
            raise
        raise AssertionError("unreachable")


async def evaluate(model: decisions.DecisionModel, **kwargs) -> DecisionResponse:
    return await model.evaluate(
        input=kwargs.pop("input", "The caller asked for a table."),
        decisions=kwargs.pop("decisions", QUESTIONS),
        **kwargs,
    )


async def test_metrics_reach_listeners_on_the_calling_loop() -> None:
    model = StaticModel(DecisionResponse(results=valid_results()))
    loops: list[asyncio.AbstractEventLoop] = []
    model.on("metrics_collected", lambda _: loops.append(asyncio.get_running_loop()))
    await evaluate(model)
    assert loops == [asyncio.get_running_loop()]


async def test_results_usage_and_identity_are_reported_once() -> None:
    model = StaticModel(
        DecisionResponse(
            results=valid_results(),
            model="resolved-model",
            request_id="request-1",
            input_tokens=50,
            output_tokens=5,
        )
    )
    collected = []
    model.on("metrics_collected", collected.append)
    response = await evaluate(model)

    assert response.results.keys() == QUESTIONS.keys()
    assert response.errors == {}
    assert (response.model, response.provider) == ("resolved-model", "test-provider")
    [(_, definitions)] = model.requests
    assert definitions == QUESTIONS
    [metrics] = collected
    assert isinstance(metrics, DecisionMetrics)
    assert TypeAdapter(AgentMetrics).validate_json(metrics.model_dump_json()) == metrics
    assert (metrics.input_tokens, metrics.output_tokens) == (50, 5)
    assert metrics.request_id == "request-1"
    assert metrics.metadata.model_name == "resolved-model"
    assert metrics.metadata.model_provider == "test-provider"


async def test_model_identity_falls_back_to_configured_model() -> None:
    model = StaticModel(DecisionResponse(results=valid_results()))
    response = await evaluate(model)
    assert (response.model, response.provider) == ("configured-model", "test-provider")


async def test_definitions_are_copied_before_reaching_the_provider() -> None:
    model = StaticModel(DecisionResponse(results=valid_results()))
    await evaluate(model)
    [(_, definitions)] = model.requests
    assert definitions is not QUESTIONS
    assert definitions["intent"].options is not QUESTIONS["intent"].options


@pytest.mark.parametrize(
    ("name", "result", "error"),
    [
        ("human", ChoiceResult(value="booking"), "wrong result kind"),
        ("intent", ChoiceResult(value="invented"), "unknown choice"),
        (
            "intent",
            ChoiceResult(value="booking", probabilities={"booking": 1.0}),
            "choice distribution does not match options",
        ),
        (
            "intent",
            ChoiceResult(value="other", probabilities={"booking": 0.8, "other": 0.2}),
            "choice is not a most probable option",
        ),
        (
            "frustration",
            ScoreResult(value=1.0, probabilities={0: 0.5, 1: 0.5}, levels=["Calm", "Annoyed"]),
            "score distribution does not match levels",
        ),
        (
            "frustration",
            ScoreResult(
                value=2.5,
                probabilities={0: 0.0, 1: 0.0, 2: 1.0},
                levels=["Calm", "Annoyed", "Angry"],
            ),
            "score is outside the defined scale",
        ),
    ],
)
async def test_invalid_answer_is_reported_without_dropping_the_batch(
    name: str, result: decisions.DecisionResult, error: str
) -> None:
    results = valid_results()
    results[name] = result
    model = StaticModel(DecisionResponse(results=results))
    response = await evaluate(model)
    assert response.errors == {name: error}
    assert response.results.keys() == QUESTIONS.keys() - {name}


async def test_missing_answer_is_reported_per_decision() -> None:
    results = valid_results()
    del results["human"], results["intent"]
    model = StaticModel(DecisionResponse(results=results, errors={"intent": "provider refused"}))
    response = await evaluate(model)
    assert response.errors == {"human": "missing decision answer", "intent": "provider refused"}
    assert set(response.results) == {"frustration"}


async def test_core_does_not_enforce_provider_rounding() -> None:
    # Distributions that don't sum to one, or a score away from its expected index, are
    # left to each provider to judge against its own rounding behavior.
    results = valid_results()
    results["intent"] = ChoiceResult(value="booking", probabilities={"booking": 0.9, "other": 0.3})
    results["frustration"] = ScoreResult(
        value=0.2, probabilities={0: 0.1, 1: 0.4, 2: 0.5}, levels=["Calm", "Annoyed", "Angry"]
    )
    model = StaticModel(DecisionResponse(results=results))
    response = await evaluate(model)
    assert response.errors == {}
    assert response.results.keys() == QUESTIONS.keys()


@pytest.mark.parametrize("failure", ["unknown decisions", "both a result and an error"])
async def test_malformed_response_raises_after_reporting_usage(failure: str) -> None:
    response = DecisionResponse(results=valid_results(), input_tokens=50, output_tokens=5)
    if failure == "unknown decisions":
        response.results["extra"] = ProbabilityResult(value=0.5)
    else:
        response.errors["human"] = "invalid answer"
    model = StaticModel(response)
    collected = []
    model.on("metrics_collected", collected.append)
    with pytest.raises(APIError, match=failure):
        await evaluate(model)
    [metrics] = collected
    assert (metrics.input_tokens, metrics.output_tokens) == (50, 5)


async def test_retryable_errors_obey_connection_options() -> None:
    model = StaticModel(
        APIStatusError("unavailable", status_code=503),
        DecisionResponse(results=valid_results()),
    )
    response = await evaluate(model, conn_options=APIConnectOptions(max_retry=1, retry_interval=0))
    assert len(model.requests) == 2
    assert response.errors == {}


async def test_extra_headers_reach_every_attempt() -> None:
    model = StaticModel(
        APIStatusError("unavailable", status_code=503),
        DecisionResponse(results=valid_results()),
        DecisionResponse(results=valid_results()),
    )
    await evaluate(
        model,
        conn_options=APIConnectOptions(max_retry=1, retry_interval=0),
        extra_headers={"X-Feature": "test"},
    )
    await evaluate(model)
    assert model.headers == [{"X-Feature": "test"}, {"X-Feature": "test"}, {}]


async def test_non_retryable_errors_are_not_retried() -> None:
    model = StaticModel(APIStatusError("unauthorized", status_code=401))
    with pytest.raises(APIStatusError):
        await evaluate(model, conn_options=APIConnectOptions(max_retry=2, retry_interval=0))
    assert len(model.requests) == 1


@pytest.mark.parametrize("max_retry", [0, 1])
async def test_request_timeout_preserves_retry_count_and_phase(max_retry: int) -> None:
    model = HangingModel()
    collected = []
    model.on("metrics_collected", collected.append)
    with pytest.raises(APITimeoutError) as error:
        await evaluate(
            model,
            decisions={"check": decisions.Probability("True?")},
            conn_options=APIConnectOptions(
                max_retry=max_retry, retry_interval=0, read_timeout=0.01
            ),
        )
    assert len(model.requests) == max_retry + 1
    for _ in model.requests:
        await asyncio.wait_for(model.cancelled.get(), timeout=1)
    assert error.value.timeout == "read"
    assert collected == []


async def test_empty_batch_skips_the_provider() -> None:
    model = StaticModel()
    response = await evaluate(model, decisions={})
    assert response.results == {}
    assert model.requests == []


async def test_unsupported_kind_fails_before_provider_request() -> None:
    model = StaticModel(kinds=["probability"])
    with pytest.raises(ValueError, match="does not support"):
        await evaluate(model)
    assert model.requests == []


@pytest.mark.parametrize(
    ("definition", "error"),
    [
        (decisions.Probability("  "), "non-empty prompt"),
        (decisions.Choice("Intent?", options={"only": "One option"}), "at least two named"),
        (decisions.Score("Level?", levels=["Only"]), "at least two described"),
    ],
)
async def test_invalid_definitions_fail_before_provider_request(
    definition: decisions.Decision, error: str
) -> None:
    model = StaticModel()
    with pytest.raises(ValueError, match=error):
        await evaluate(model, decisions={"check": definition})
    assert model.requests == []


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_probabilities_must_be_finite_and_bounded(value: float) -> None:
    with pytest.raises(ValidationError):
        decisions.ProbabilityResult(value=value)


class AudioModel(StaticModel):
    """Records the audio requests it receives."""

    def __init__(self, *outcomes: DecisionResponse | Exception) -> None:
        super().__init__(*outcomes)
        self._capabilities = decisions.DecisionCapabilities(
            decision_kinds=["probability", "choice", "score"], input_modalities=["text", "audio"]
        )
        self.audio_requests: list[tuple[str, rtc.AudioFrame]] = []

    async def _evaluate_impl(
        self,
        *,
        input: str,
        decisions: Mapping[str, decisions.Decision],
        conn_options: APIConnectOptions,
        extra_headers: Mapping[str, str],
        audio: rtc.AudioFrame | None = None,
    ) -> DecisionResponse:
        if audio is not None:
            self.audio_requests.append((input, audio))
        return await super()._evaluate_impl(
            input=input,
            decisions=decisions,
            conn_options=conn_options,
            extra_headers=extra_headers,
        )


def audio_frames(count: int) -> list[rtc.AudioFrame]:
    return [
        rtc.AudioFrame.create(sample_rate=16000, num_channels=1, samples_per_channel=1600)
        for _ in range(count)
    ]


def test_input_modalities_default_to_text() -> None:
    capabilities = decisions.DecisionCapabilities(decision_kinds=["probability"])
    assert capabilities.input_modalities == ["text"]


async def test_audio_only_model_requires_audio() -> None:
    model = StaticModel(DecisionResponse(results=valid_results()))
    model._capabilities = decisions.DecisionCapabilities(
        decision_kinds=["probability", "choice", "score"], input_modalities=["audio"]
    )
    with pytest.raises(ValueError, match="requires audio"):
        await evaluate(model)
    assert model.requests == []


async def test_audio_fails_before_provider_request_without_audio_input() -> None:
    model = StaticModel(DecisionResponse(results=valid_results()))
    with pytest.raises(ValueError, match="does not support audio"):
        await evaluate(model, audio=audio_frames(1))
    assert model.requests == []


@pytest.mark.parametrize("container", [list, tuple])
async def test_audio_is_combined_and_passed_to_the_hook(container: type) -> None:
    model = AudioModel(DecisionResponse(results=valid_results()))
    response = await evaluate(model, input="A support call.", audio=container(audio_frames(3)))
    [(sent, audio)] = model.audio_requests
    assert sent == "A support call."
    assert audio.samples_per_channel == 4800
    assert response.results.keys() == QUESTIONS.keys()


async def test_audio_model_without_audio_receives_no_audio() -> None:
    model = AudioModel(DecisionResponse(results=valid_results()))
    await evaluate(model)
    assert model.audio_requests == []
    assert [sent for sent, _ in model.requests] == ["The caller asked for a table."]


class LegacyTextModel(StaticModel):
    """An override written before ``_evaluate_impl`` took ``audio``."""

    async def _evaluate_impl(  # type: ignore[override]
        self,
        *,
        input: str,
        decisions: Mapping[str, decisions.Decision],
        conn_options: APIConnectOptions,
        extra_headers: Mapping[str, str],
    ) -> DecisionResponse:
        return await super()._evaluate_impl(
            input=input,
            decisions=decisions,
            conn_options=conn_options,
            extra_headers=extra_headers,
        )


async def test_text_override_without_an_audio_parameter_still_evaluates() -> None:
    model = LegacyTextModel(DecisionResponse(results=valid_results()))
    response = await evaluate(model)
    assert response.results.keys() == QUESTIONS.keys()


async def test_empty_audio_is_rejected() -> None:
    model = AudioModel()
    with pytest.raises(ValueError, match="buffer is empty"):
        await evaluate(model, audio=[])


async def test_input_is_required_without_audio() -> None:
    model = StaticModel(DecisionResponse(results=valid_results()))
    with pytest.raises(ValueError, match="input is required"):
        await model.evaluate(decisions=QUESTIONS)
    assert model.requests == []


async def test_string_input_is_sent_as_is() -> None:
    model = StaticModel(DecisionResponse(results=valid_results()))
    await evaluate(model, input="  Caller: I want a refund.\n")
    [(sent, _)] = model.requests
    assert sent == "  Caller: I want a refund.\n"


async def test_chat_context_input_is_sent_as_a_transcript() -> None:
    context = ChatContext.empty()
    context.add_message(role="user", content="Book a table, please.")
    context.add_message(role="assistant", content="For how many?")
    model = StaticModel(DecisionResponse(results=valid_results()))
    await evaluate(model, input=context)
    [(sent, _)] = model.requests
    assert sent == "user: Book a table, please.\nassistant: For how many?"


def conversation() -> ChatContext:
    return ChatContext(
        [
            ChatMessage(role="system", content=["Answer only in Spanish."]),
            ChatMessage(role="developer", content=["Internal instructions."]),
            AgentConfigUpdate(instructions="More internal instructions."),
            ChatMessage(
                role="user",
                content=["Book a table.", ImageContent(image="https://example.com/image.png")],
            ),
            FunctionCall(call_id="call-1", name="book", arguments='{"party_size": 2}'),
            FunctionCallOutput(call_id="call-1", name="book", output="No tables", is_error=True),
            AgentHandoff(old_agent_id="booking", new_agent_id="receptionist"),
            ChatMessage(
                role="assistant",
                content=['<expr value="warm"/>I can offer seven.'],
                interrupted=True,
            ),
        ]
    )


def test_transcript_keeps_only_user_and_assistant_text_by_default() -> None:
    assert _format_transcript(conversation()) == (
        "user: Book a table.\nassistant: I can offer seven."
    )


def test_transcript_includes_context_events_when_asked() -> None:
    assert _format_transcript(conversation(), include_context_events=True) == (
        "user: Book a table.\n"
        '[function call: book({"party_size": 2})]\n'
        "[function error: No tables]\n"
        "[agent handoff: booking -> receptionist]\n"
        "assistant: I can offer seven. [interrupted]"
    )


CHECK: dict[str, decisions.Decision] = {"check": decisions.Probability("True?")}


class SwitchModel(StaticModel):
    """Answers as ``name`` until ``failure`` is set to an error to raise, or to ``"hang"``."""

    def __init__(
        self,
        name: str,
        failure: Exception | Literal["hang"] | None = None,
        *,
        kinds: list[decisions.DecisionKind] | None = None,
    ) -> None:
        super().__init__(kinds=kinds)
        self.name = name
        self.failure = failure
        self.cancelled = asyncio.Event()
        self.started = asyncio.Event()
        self.probe_gate = asyncio.Event()
        self.probe_gate.set()

    @property
    def model(self) -> str:
        return self.name

    async def _evaluate_impl(
        self,
        *,
        input: str,
        decisions: Mapping[str, decisions.Decision],
        conn_options: APIConnectOptions,
        extra_headers: Mapping[str, str],
        audio: rtc.AudioFrame | None = None,
    ) -> DecisionResponse:
        self.requests.append((input, decisions))
        self.headers.append(extra_headers)
        self.options.append(conn_options)
        self.started.set()
        if len(self.requests) == 2:
            await self.probe_gate.wait()
        if self.failure == "hang":
            try:
                await asyncio.Event().wait()
            finally:
                self.cancelled.set()
        if isinstance(self.failure, Exception):
            raise self.failure
        return DecisionResponse(results={name: ProbabilityResult(value=0.9) for name in decisions})


def fallback(
    *models: decisions.DecisionModel, **kwargs
) -> tuple[DecisionModelFallbackAdapter, list[tuple[str, bool]]]:
    """A fallback adapter and the availability changes it reports, as (model, available)."""
    adapter = DecisionModelFallbackAdapter(list(models), **kwargs)
    events: list[tuple[str, bool]] = []
    adapter.on(
        "decision_availability_changed", lambda ev: events.append((ev.model.model, ev.available))
    )
    return adapter, events


async def test_fallback_replaces_phase_timeouts_for_attempts_and_probes() -> None:
    primary = SwitchModel("first", RuntimeError("offline"))
    secondary = SwitchModel("second")
    adapter, _ = fallback(primary, secondary, attempt_timeout=15)
    try:
        await evaluate(adapter, decisions=CHECK, conn_options=APIConnectOptions(connect_timeout=2))
        await until(lambda: len(primary.options) == 2, "no recovery probe")
        for options in [*primary.options, *secondary.options]:
            assert options.pool_timeout == options.connect_timeout == 15
            assert options.read_timeout == options.write_timeout == 15
    finally:
        await adapter.aclose()


async def test_fallback_sends_extra_headers_to_every_model_and_recovery_check() -> None:
    primary = SwitchModel("primary", APIConnectionError("down"))
    secondary = SwitchModel("secondary")
    adapter, _ = fallback(primary, secondary)

    response = await evaluate(adapter, decisions=CHECK, extra_headers={"X-Feature": "test"})
    assert response.model == "secondary"
    assert secondary.headers == [{"X-Feature": "test"}]
    await until(lambda: len(primary.headers) == 2, "recovery check")
    # the request, then the recovery check
    assert primary.headers == [{"X-Feature": "test"}, {"X-Feature": "test"}]

    assert (await evaluate(adapter, decisions=CHECK)).model == "secondary"
    assert secondary.headers[-1] == {}
    await adapter.aclose()


async def test_fallback_skips_a_failed_model_until_it_answers_again() -> None:
    primary = SwitchModel("primary", APIConnectionError("down"))
    primary.probe_gate.clear()
    adapter, events = fallback(primary, SwitchModel("secondary"))

    assert (await evaluate(adapter, decisions=CHECK)).model == "secondary"
    assert events == [("primary", False)]
    assert adapter.model == "secondary"

    await until(lambda: len(primary.requests) == 2, "primary recovery check")
    primary.failure = None
    # The next batch still skips the primary while its recovery check is pending.
    assert (await evaluate(adapter, decisions=CHECK)).model == "secondary"
    primary.probe_gate.set()
    await until(lambda: adapter.model == "primary" and len(events) == 2, "primary recovered")
    assert events == [("primary", False), ("primary", True)]
    assert (await evaluate(adapter, decisions=CHECK)).model == "primary"
    await adapter.aclose()


@pytest.mark.parametrize(
    "failure", [APIStatusError("unauthorized", status_code=401), RuntimeError("boom")]
)
async def test_fallback_moves_on_after_any_request_failure(failure: Exception) -> None:
    adapter, events = fallback(SwitchModel("primary", failure), SwitchModel("secondary"))
    assert (await evaluate(adapter, decisions=CHECK)).model == "secondary"
    assert events == [("primary", False)]
    await adapter.aclose()


@pytest.mark.parametrize(("options", "timeout"), [({}, 1.0), ({"attempt_timeout": 0.5}, 0.5)])
async def test_fallback_applies_its_own_timeout_to_each_model(
    options: dict[str, float], timeout: float
) -> None:
    primary = SwitchModel("primary", "hang")
    adapter, _ = fallback(primary, SwitchModel("secondary"), **options)
    task = asyncio.create_task(
        evaluate(
            adapter, decisions=CHECK, conn_options=APIConnectOptions(max_retry=3, read_timeout=10)
        )
    )
    await asyncio.wait_for(primary.started.wait(), timeout=1)
    _core.skip_host_time(timeout)
    assert (await asyncio.wait_for(task, timeout=1)).model == "secondary"
    await asyncio.wait_for(primary.cancelled.wait(), timeout=1)
    await adapter.aclose()


async def test_fallback_close_waits_for_recovery_attempt_cleanup() -> None:
    cleaning = asyncio.Event()
    released = asyncio.Event()
    settled = asyncio.Event()

    class Recovering(SwitchModel):
        async def _evaluate_impl(self, **kwargs) -> DecisionResponse:  # type: ignore[override]
            try:
                return await super()._evaluate_impl(**kwargs)
            except asyncio.CancelledError:
                cleaning.set()
                await released.wait()
                settled.set()
                raise

    primary = Recovering("primary", APIConnectionError("down"))
    primary.probe_gate.clear()
    adapter, _ = fallback(primary, SwitchModel("secondary"))
    await evaluate(adapter, decisions=CHECK)
    await until(lambda: len(primary.requests) == 2, "primary recovery check")
    close = asyncio.create_task(adapter.aclose())
    await asyncio.wait_for(cleaning.wait(), timeout=1)
    try:
        assert not close.done()
    finally:
        released.set()
        await asyncio.wait_for(close, timeout=1)
        await asyncio.wait_for(settled.wait(), timeout=1)


async def test_fallback_caller_cancellation_does_not_mark_a_model_unavailable() -> None:
    secondary = SwitchModel("secondary")
    primary = SwitchModel("primary", "hang")
    adapter, events = fallback(primary, secondary, attempt_timeout=1.0)
    task = asyncio.create_task(evaluate(adapter, decisions=CHECK))
    await asyncio.wait_for(primary.started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.wait_for(primary.cancelled.wait(), timeout=1)
    assert events == []
    assert secondary.requests == []
    await adapter.aclose()


async def test_fallback_total_deadline_cancels_only_the_current_batch() -> None:
    primary = SwitchModel("primary", "hang")
    secondary = SwitchModel("secondary")
    adapter, events = fallback(primary, secondary, attempt_timeout=10)
    try:
        task = asyncio.create_task(
            evaluate(adapter, decisions=CHECK, conn_options=APIConnectOptions(total_timeout=2))
        )
        await asyncio.wait_for(primary.started.wait(), timeout=1)
        _core.skip_host_time(2)
        with pytest.raises(APITimeoutError) as error:
            await asyncio.wait_for(task, timeout=1)
        assert error.value.timeout == "total"
        await asyncio.wait_for(primary.cancelled.wait(), timeout=1)
        assert events == []
        assert secondary.requests == []
        primary.failure = None
        assert (await evaluate(adapter, decisions=CHECK)).model == "primary"
    finally:
        await adapter.aclose()


async def test_fallback_starts_no_background_check_after_aclose() -> None:
    primary = SwitchModel("primary", "hang")
    secondary = SwitchModel("secondary")
    adapter, _ = fallback(primary, secondary, attempt_timeout=0.5)
    request = asyncio.create_task(evaluate(adapter, decisions=CHECK))
    await asyncio.wait_for(primary.started.wait(), timeout=1)
    await adapter.aclose()

    with pytest.raises(APIStatusError, match="fallback cancelled") as error:
        await request
    assert error.value.status_code == 499
    await asyncio.wait_for(primary.cancelled.wait(), timeout=1)
    assert secondary.requests == []
    assert len(primary.requests) == 1


async def test_fallback_retries_every_model_once_all_are_unavailable() -> None:
    down = APIConnectionError("down")
    secondary = SwitchModel("secondary", down)
    adapter, events = fallback(SwitchModel("primary", down), secondary)

    # both are SwitchModel, so only the model ids tell them apart
    with pytest.raises(APIConnectionError, match=r"\(primary\).*\(secondary\)"):
        await evaluate(adapter, decisions=CHECK)
    await until(lambda: len(secondary.requests) == 2, "secondary recovery check")

    secondary.failure = None
    assert (await evaluate(adapter, decisions=CHECK)).model == "secondary"
    assert events == [("primary", False), ("secondary", False), ("secondary", True)]
    await adapter.aclose()


async def test_fallback_returns_partial_errors_from_the_answering_model() -> None:
    results = valid_results()
    del results["intent"]
    secondary = SwitchModel("secondary")
    adapter, events = fallback(
        StaticModel(DecisionResponse(results=results, errors={"intent": "declined"})), secondary
    )
    response = await evaluate(adapter)
    assert response.errors == {"intent": "declined"}
    assert secondary.requests == []
    assert events == []


async def test_fallback_reports_usage_once_per_request() -> None:
    adapter, _ = fallback(SwitchModel("primary"), SwitchModel("secondary"))
    collected: list[DecisionMetrics] = []
    adapter.on("metrics_collected", collected.append)
    await evaluate(adapter, decisions=CHECK)
    [metrics] = collected
    assert metrics.metadata is not None and metrics.metadata.model_name == "primary"


async def test_fallback_empty_batch_does_not_bring_a_model_back() -> None:
    primary = SwitchModel("primary", APIConnectionError("down"))
    adapter, events = fallback(primary, SwitchModel("secondary"))
    await evaluate(adapter, decisions=CHECK)
    await until(lambda: len(primary.requests) == 2, "primary recovery check")

    # an empty batch never reaches a provider, so it says nothing about the primary
    assert (await evaluate(adapter, decisions={})).results == {}
    assert len(primary.requests) == 2
    assert events == [("primary", False)]
    await adapter.aclose()


async def test_fallback_supports_the_kinds_every_model_supports() -> None:
    primary = SwitchModel("primary", kinds=["probability", "choice"])
    adapter, events = fallback(primary, SwitchModel("secondary", kinds=["score", "probability"]))
    assert adapter.capabilities.decision_kinds == ["probability"]
    with pytest.raises(ValueError, match="does not support 'choice'"):
        await evaluate(adapter, decisions={"intent": QUESTIONS["intent"]})
    assert primary.requests == []
    assert events == []


def test_fallback_requires_models_with_a_shared_kind() -> None:
    with pytest.raises(ValueError, match="at least one decision model"):
        DecisionModelFallbackAdapter([])
    with pytest.raises(ValueError, match="share no decision kind"):
        DecisionModelFallbackAdapter(
            [SwitchModel("a", kinds=["choice"]), SwitchModel("b", kinds=["score"])]
        )
    audio_only = SwitchModel("b", kinds=["choice"])
    audio_only._capabilities = decisions.DecisionCapabilities(
        decision_kinds=["choice"], input_modalities=["audio"]
    )
    with pytest.raises(ValueError, match="take text input"):
        DecisionModelFallbackAdapter([SwitchModel("a", kinds=["choice"]), audio_only])


async def test_retry_budget_is_per_member() -> None:
    primary = StaticModel(APIConnectionError("down"), DecisionResponse(results=valid_results()))
    secondary = SwitchModel("secondary")
    adapter, events = fallback(primary, secondary, max_retry_per_model=1, retry_interval=0)
    try:
        response = await evaluate(adapter)
        assert response.results == valid_results()
        assert len(primary.requests) == 2
        assert secondary.requests == []
        assert events == []
    finally:
        await adapter.aclose()


async def test_total_timeout_cancels_a_pending_attempt() -> None:
    model = HangingModel()
    with pytest.raises(APITimeoutError) as error:
        await evaluate(model, conn_options=APIConnectOptions(total_timeout=0.05))
    assert error.value.timeout == "total"
    await asyncio.wait_for(model.cancelled.get(), timeout=1)
    assert len(model.requests) == 1
