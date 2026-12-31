"""Labeled response recognition through ordinary sessions and the production routing boundary."""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import math
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from livekit.agents import (
    Agent,
    DelegationOptions,
    InputRequired,
    TextSession,
    VoiceSession,
    llm,
)
from livekit.agents.a2a import RemoteAgent
from livekit.agents.storage import ContextStore
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from tests.fakes import FakeLLM, Hang, last_input, tool_call, until
from tests.host.a2a_peer import serving

from .models import write_live_report


@dataclass(frozen=True)
class RoutingCase:
    id: str
    split: Literal["development", "heldout"]
    request: str
    questions: tuple[str, ...]
    presentation: str
    human: str
    matches: tuple[int, ...]
    unclear: bool
    because: str


def routing_cases() -> list[RoutingCase]:
    corpus = json.loads((Path(__file__).parents[1] / "cases/input_routing.json").read_text())
    cases = []
    for item in corpus["cases"]:
        scenario = corpus["scenarios"][item["scenario"]]
        case = RoutingCase(
            **{key: value for key, value in item.items() if key != "scenario" and key != "matches"},
            request=scenario["request"],
            questions=tuple(scenario["questions"]),
            presentation=scenario["presentation"],
            matches=tuple(item["matches"]),
        )
        if len(set(case.questions)) != len(case.questions):
            raise ValueError(f"{case.id}: source questions must be distinguishable")
        if len(set(case.matches)) != len(case.matches) or any(
            index < 0 or index >= len(case.questions) for index in case.matches
        ):
            raise ValueError(f"{case.id}: an expected source is not in the scenario")
        if case.unclear and case.matches:
            raise ValueError(f"{case.id}: unclear must not select a source")
        cases.append(case)
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("routing case IDs must be unique")
    return cases


class RoutingModel(llm.LLM):
    """Observe real provider output; optional prompt experiments keep native tools and validation.
    `prompt` replaces the instructions of the requests that offer `tool`."""

    def __init__(
        self, model: llm.LLM, *, prompt: str | None = None, tool: str = "route_input_response"
    ) -> None:
        super().__init__()
        self.inner = model
        self.scripted: Callable[[str, dict[str, Any]], llm.FunctionToolCall | None] | None = None
        """Given the tool a request offers and its input, what answers in the model's place."""
        self.prompt = prompt
        self.tool = tool
        self.requests: list[llm.ChatContext] = []
        self.calls: list[llm.FunctionToolCall] = []
        self.durations: list[tuple[str, float]] = []
        """The tool each finished request offered, and how long it took."""

    @property
    def model(self) -> str:
        return self.inner.model

    @property
    def provider(self) -> str:
        return self.inner.provider

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **kwargs: Any,
    ) -> llm.LLMStream:
        if self.scripted is not None:
            answer = self.scripted(_offered(tools), json.loads(last_input(chat_ctx) or ""))
            if answer is not None:
                return FakeLLM([answer]).chat(
                    chat_ctx=chat_ctx, tools=tools, conn_options=conn_options
                )
        history = chat_ctx.copy()
        if self.prompt is not None and _offered(tools) == self.tool:
            first = history.items[0]
            assert first.type == "message" and first.role == "system"
            items = history.items
            items[0] = llm.ChatMessage(
                id=first.id, role="system", content=[self.prompt], created_at=first.created_at
            )
            history = llm.ChatContext(items=items)
        self.requests.append(history.copy())
        return _RoutingStream(
            self, chat_ctx=history, tools=tools or [], conn_options=conn_options, extra=kwargs
        )


def _offered(tools: list[llm.Tool] | None) -> str:
    """The one tool a routing request offers."""
    assert tools is not None
    [tool] = tools
    assert isinstance(tool, llm.RawFunctionTool)
    return tool.info.name


class _RoutingStream(llm.LLMStream):
    def __init__(self, model: RoutingModel, *, extra: dict[str, Any], **kwargs: Any) -> None:
        self.extra = extra
        super().__init__(model, **kwargs)

    async def _run(self) -> None:
        assert isinstance(self._llm, RoutingModel)
        started = perf_counter()
        try:
            async with self._llm.inner.chat(
                chat_ctx=self._chat_ctx,
                tools=self._tools,
                conn_options=self._conn_options,
                **self.extra,
            ) as stream:
                async for chunk in stream:
                    if chunk.delta is not None:
                        self._llm.calls.extend(chunk.delta.tool_calls)
                    self.send(chunk)
        finally:
            self._llm.durations.append((_offered(self._tools), perf_counter() - started))


async def evaluate_routing(case: RoutingCase, model: RoutingModel, directory: Path) -> None:
    """Script the conversational model; recognize the person's response with the supplied model."""
    calls = [tool_call("ask", question=question) for question in case.questions]
    presentation = (
        tool_call(
            "present_input_requests", requests=list(range(len(calls))), text=case.presentation
        )
        if len(calls) > 1
        else case.presentation
    )
    agent = Agent(
        name="intake",
        instructions="Collect the details the tools request.",
        llm=FakeLLM([calls, presentation, "Thank you."]),
    )

    @agent.tool
    async def ask(question: str) -> InputRequired:
        """Request a detail from the person."""
        return InputRequired(question)

    store = ContextStore()
    session = TextSession(agent=agent, delegation=DelegationOptions(routing_model=model))
    observed: dict[str, object] = {"case": asdict(case)}
    try:
        opened = await session.run(case.request, context=store.bind())
        assert opened.status == "input_required" and opened.question == case.presentation
        started = perf_counter()
        await session.run(case.human, context=store.bind())
        observed["turn_seconds"] = perf_counter() - started
        assert len(model.requests) == 1, "one eligible human turn should invoke its detector once"
        assert len(model.calls) == 1 and model.calls[0].name == "route_input_response"
        history = model.requests[0]
        prompt = history.items[0].text_content or ""
        offered = json.loads(history.items[-1].text_content or "{}")["candidates"]
        assert sorted(item["question"] for item in offered) == sorted(case.questions), (
            "the native classifier did not offer every presented source exactly once"
        )
        expected_questions = {case.questions[index] for index in case.matches}
        expected = {
            "candidates": sorted(
                item["index"] for item in offered if item["question"] in expected_questions
            ),
            "unclear": case.unclear,
        }
        actual = json.loads(model.calls[0].arguments)
        actual["candidates"] = sorted(actual["candidates"])
        observed.update(
            expected=expected,
            actual=actual,
            detector_seconds=sum(seconds for _, seconds in model.durations),
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            prompt=prompt,
            offered=offered,
        )
        state = await store.load_session()
        assert state.current_agent is not None
        inputs = state.current_agent.input_requests.values()
        answered = {
            request.source_message.text_content
            for request in inputs
            if request.response_message is not None
        }
        observed["native_matches"] = sorted(case.questions.index(question) for question in answered)
        observed["native_states"] = {
            request.source_message.text_content: request.state
            for request in state.current_agent.input_requests.values()
        }
        # JSON equality keeps False distinct from a malformed numeric verdict of 0.
        assert json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True), (
            f"{case.id}: expected input routing {expected}, received {actual}. {case.because}"
        )
        assert answered == expected_questions, "native reservations disagree with the verdict"
        for request in state.current_agent.input_requests.values():
            if request.response_message is not None:
                assert request.response_message.text_content == case.human
            else:
                assert request.state == "open", "an unmatched source did not remain open"
        observed["passed"] = True
    except BaseException as error:
        observed.update(passed=False, error_type=type(error).__name__)
        raise
    finally:
        write_live_report(
            directory,
            models={"frontend": "scripted", "routing": model.model},
            turns=[{"human": case.human}],
            state=await store.load_session(),
            observations=observed,
        )


@dataclass(frozen=True)
class CallTask:
    """A task of the remote agent: running, or waiting for the answer to its `question`."""

    request: str
    question: str | None = None
    human: str | None = None  # what the person said for it, when not the request itself
    progress: str | None = None  # what the running task last reported


@dataclass(frozen=True, kw_only=True)
class CallCase:
    """A remote call the frontend makes for `human`, and what should happen to it."""

    id: str
    split: Literal["development", "heldout"]
    kind: str
    tasks: tuple[CallTask, ...]
    human: str
    request: str
    action: Literal["new", "skip", "continue", "respond", "unclear"]
    task: int | None
    because: str
    selected: int | None = None  # the task the frontend names in the call
    accepts: tuple[str, ...] = ()  # other actions that do the person no harm here
    after_talk: bool = False  # small talk comes before `human`
    unheld: bool = False  # the session did not take `human` for an answer to the question
    unheard: bool = False  # the last task's question is cut off before the person hears it


CALL_TOOL = "route_remote_call"
# what the routing model answers to the turns before the one it is judged on
NOTHING_TO_DO: dict[str, dict[str, Any]] = {
    CALL_TOOL: {"action": "new", "candidate": None, "response": None},
    "route_input_response": {"candidates": [], "unclear": False},
}


@functools.cache
def _corpus(name: str) -> dict[str, Any]:
    corpus: dict[str, Any] = json.loads((Path(__file__).parents[1] / "cases" / name).read_text())
    cases = {item["id"]: item for item in corpus["cases"]}
    if len(cases) != len(corpus["cases"]):
        raise ValueError(f"case IDs in {name} must be unique")
    for item in corpus["cases"]:
        # a case can repeat another one under a new condition
        item.update({**cases.get(item.pop("like", ""), {}), **item})
        item["tasks"] = tuple(
            task if isinstance(task, CallTask) else CallTask(**task) for task in item["tasks"]
        )
    return corpus


def call_cases() -> list[CallCase]:
    return [CallCase(**case) for case in _corpus("call_routing.json")["cases"]]


async def evaluate_call_routing(case: CallCase, model: RoutingModel, directory: Path) -> None:
    """Judge with `model` what happens to the call the frontend makes for the case's words."""
    call: dict[str, Any] = {"request": case.request}
    if case.selected is not None:
        call["task_id"] = f"task-{case.selected}"

    talk = _corpus("call_routing.json")["talk"] if case.after_talk else []
    answers: dict[str, str | llm.FunctionToolCall] = {
        **{
            task.human or task.request: tool_call("travel", request=task.request)
            for task in case.tasks
        },
        **dict(talk),
        case.human: tool_call("travel", **call),
    }

    cut_off = Hang()

    def frontend(history: llm.ChatContext) -> Any:
        latest = last_input(history) or ""
        human = [
            item.text_content
            for item in history.items
            if item.type == "message" and item.role == "user"
        ][-1]
        asked = next((t.question for t in case.tasks if t.question and t.question in latest), None)
        if asked and human != case.human:
            return [cut_off, asked] if case.unheard and asked == case.tasks[-1].question else asked
        # each of the person's messages is answered once
        return answers.pop(human or "", "OK.")

    def scripted(offered: str, asked: dict[str, Any]) -> llm.FunctionToolCall | None:
        human = (
            asked.get("latest_message")
            or [entry["text"] for entry in asked["history"] if entry["role"].lower() == "user"][-1]
        )
        if human == case.human and not (case.unheld and offered != CALL_TOOL):
            return None
        return tool_call(offered, **NOTHING_TO_DO[offered])

    # a voice session forwards an answer itself, so only a text session's call is judged
    text = case.action == "respond" and not case.unheld
    store = ContextStore()
    model.scripted = scripted
    observed: dict[str, Any] = {"case": asdict(case)}
    try:
        async with serving() as peer:

            def events(message: dict[str, Any]) -> list[dict[str, Any] | asyncio.Event]:
                number = len(peer.messages) - 1
                task = {
                    "id": message.get("taskId", f"task-{number}"),
                    "contextId": message.get("contextId", "travel-context"),
                }
                known = case.tasks[number] if number < len(case.tasks) else CallTask("")
                state = "INPUT_REQUIRED" if known.question else "COMPLETED" if text else "WORKING"
                status: dict[str, Any] = {"state": f"TASK_STATE_{state}"}
                if words := known.question or known.progress:
                    status["message"] = {
                        "messageId": f"{task['id']}-status",
                        "role": "ROLE_AGENT",
                        "parts": [{"text": words}],
                    }
                update = {"task": {**task, "status": status}}
                return [update] if text else [update, asyncio.Event()]

            peer.events = events
            remote = RemoteAgent(peer.url, name="travel", description="Bookings and orders.")
            agent = Agent(
                name="desk",
                instructions="Help the person.",
                tools=[remote.as_tool()],
                llm=FakeLLM(frontend),
            )
            delegation = DelegationOptions(routing_model=model)
            if text:
                desk = TextSession(agent=agent, delegation=delegation)
                for words in [*(task.human or task.request for task in case.tasks), case.human]:
                    await desk.run(words, context=store.bind())
            else:
                async with VoiceSession(
                    context=store.bind(), vad=None, delegation=delegation
                ) as session:
                    await session.start(agent)
                    for count, task in enumerate(case.tasks, 1):
                        await session.generate_reply(user_input=task.human or task.request)
                        await until(lambda n=count: len(peer.messages) == n, "a task never started")
                        if case.unheard and count == len(case.tasks):
                            await until(cut_off.started.is_set, "the question was never asked")
                            continue
                        words = task.question or "OK."
                        await until(
                            lambda words=words: any(
                                item.type == "message" and item.text_content == words
                                for item in session.history.items
                            ),
                            "the person never heard the task's question",
                        )
                        await session.wait_for_idle()
                    for human, _ in talk:
                        await session.generate_reply(user_input=human)
                        await session.wait_for_idle()
                    if case.unheard:
                        session.interrupt()
                    await session.generate_reply(user_input=case.human)
                    await until(
                        lambda: any(offered == CALL_TOOL for offered, _ in model.durations),
                        "the call was never judged",
                        timeout=30,
                    )
        seconds = sum(seconds for offered, seconds in model.durations if offered == CALL_TOOL)
        instructions, question = model.requests[-1].items
        assert instructions.type == "message" and question.type == "message"
        prompt = instructions.text_content or ""
        observed.update(
            detector_seconds=seconds,
            input=json.loads(question.text_content or ""),
            prompt=prompt,
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        )
        verdict = next(json.loads(call.arguments) for call in model.calls if call.name == CALL_TOOL)
        observed["verdict"] = verdict
        chosen = None
        if verdict["candidate"] is not None:
            offered = observed["input"]["candidates"]
            chosen = int(offered[verdict["candidate"]]["task_id"].removeprefix("task-"))
        expected = {"action": case.action, "task": case.task}
        actual = {"action": verdict["action"], "task": chosen}
        observed.update(expected=expected, actual=actual)
        assert actual == expected or (
            verdict["action"] in case.accepts and chosen in (None, case.task)
        ), f"{case.id}: {case.because}"
        observed["passed"] = True
    except BaseException as error:
        observed.update(passed=False, error_type=type(error).__name__)
        raise
    finally:
        write_live_report(
            directory,
            models={"frontend": "scripted", "routing": model.model},
            turns=[{"human": case.human}],
            state=await store.load_session(),
            observations=observed,
        )


def verdict_summary(directory: Path) -> dict[str, object]:
    """Correct verdicts per split and kind of case, with the harmful mistakes counted alone."""
    reports = _reports(directory)
    cases = [report["observations"] for report in reports]
    judged = [case for case in cases if "actual" in case]
    correct: dict[str, dict[str, list[bool]]] = {}
    for case in cases:
        of = correct.setdefault(case["case"]["split"], {}).setdefault(case["case"]["kind"], [])
        of.append(case.get("passed") is True)
    return {
        "models": sorted({report["models"]["routing"] for report in reports}),
        "cases": len(cases),
        "correct": {
            split: {kind: f"{sum(of)}/{len(of)}" for kind, of in sorted(kinds.items())}
            for split, kinds in sorted(correct.items())
        },
        # the person's words are dropped
        "wrong_skip": sum(
            case["actual"]["action"] == "skip" and not case.get("passed") for case in judged
        ),
        # a second task runs beside the one the call is about
        "wrong_new": sum(
            case["actual"]["action"] == "new" and case["expected"]["action"] in ("continue", "skip")
            for case in judged
        ),
        "without_verdict": len(cases) - len(judged),
        "detector_seconds": _percentiles([c["detector_seconds"] for c in cases if "prompt" in c]),
        "failed_cases": {
            case["case"]["id"]: case.get("actual") for case in cases if not case.get("passed")
        },
    }


def _reports(directory: Path) -> list[dict[str, Any]]:
    """Every case's report, once: pytest links to its latest artifacts."""
    paths = {path.resolve() for path in directory.rglob("live-model-report.json")}
    if not paths:
        raise ValueError(f"no routing reports in {directory}")
    return [json.loads(path.read_text()) for path in sorted(paths)]


def _percentiles(seconds: list[float]) -> dict[str, float | None]:
    ordered = sorted(seconds)
    return {
        "p50": statistics.median(ordered) if ordered else None,
        "p95": ordered[math.ceil(len(ordered) * 0.95) - 1] if ordered else None,
    }


def routing_summary(directory: Path) -> dict[str, object]:
    """Summarize every case; failures stay in the total."""
    reports = _reports(directory)
    cases = [report["observations"] for report in reports]
    judged = [case for case in cases if "actual" in case and "expected" in case]
    return {
        "cases": len(cases),
        "exact_passes": sum(case.get("passed") is True for case in cases),
        "source_selection_passes": sum(
            json.dumps(case["actual"]["candidates"]) == json.dumps(case["expected"]["candidates"])
            for case in judged
        ),
        "unexpected_selection_cases": sum(
            bool(
                {json.dumps(index) for index in case["actual"]["candidates"]}
                - {json.dumps(index) for index in case["expected"]["candidates"]}
            )
            for case in judged
        ),
        "missed_selection_cases": sum(
            bool(
                {json.dumps(index) for index in case["expected"]["candidates"]}
                - {json.dumps(index) for index in case["actual"]["candidates"]}
            )
            for case in judged
        ),
        "without_verdict": len(cases) - len(judged),
        "detector_seconds": _percentiles([case["detector_seconds"] for case in judged]),
        "models": sorted({report["models"]["routing"] for report in reports}),
        "prompt_sha256": sorted({case["prompt_sha256"] for case in judged}),
        "failed_cases": [case["case"]["id"] for case in cases if not case.get("passed")],
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Summarize a labeled routing evaluation run.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verdicts", action="store_true", help="the run judged calls")
    args = parser.parse_args()
    summarize = verdict_summary if args.verdicts else routing_summary
    print(json.dumps(summarize(args.directory), indent=2))
