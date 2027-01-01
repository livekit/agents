from __future__ import annotations

from collections.abc import AsyncIterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ... import llm, stt, tts, vad
from ...llm.chat_context import Instructions
from ...llm.tool_context import function_tool
from ...types import NOT_GIVEN, FlushSentinel, NotGivenOr
from ...utils import is_given
from ...voice.agent import Agent, AgentTask, ModelSettings
from ...voice.turn import _migrate_turn_handling
from .utils import WorkflowInstructions

if TYPE_CHECKING:
    from ...voice.turn import TurnDetectionMode


@dataclass
class ConfirmActionResult:
    confirmed: bool
    """True only when the user clearly agreed to the action."""
    reply: str
    """What the user said, in a few words. Empty when the user gave no clear answer."""


class ConfirmActionTask(AgentTask[ConfirmActionResult]):
    """Reads one pending action back to the user and records a structured yes or no.

    Await it inside a tool, before the tool makes a change the user must agree to. The model
    decides whether the user agreed, so a backchannel such as "uh-huh", a question, or a
    new request counts as a no, in any language.

    Example:
        ```python
        @function_tool
        async def cancel_order(ctx: RunContext, order_id: str) -> str:
            answer = await ConfirmActionTask(
                f"cancel order {order_id}", chat_ctx=ctx.session.history
            )
            if not answer.confirmed:
                raise ToolError(f"Not done: the user did not agree. They said: {answer.reply}")
            return await orders.cancel(order_id)
        ```

    Args:
        action: The action in plain words, with the names, dates and amounts the user must
            hear, such as "cancel order W123, a refund of $45 to the card ending 4521".
        chat_ctx: The conversation so far. When it shows that the user already agreed to
            exactly this action, the task records the yes without asking again. Only user and
            assistant messages are kept.
        max_replies: How many user replies the task waits for a clear answer. The model must
            record an answer on the last one; if it does not, the task ends with
            ``confirmed=False``.

    The task needs a speech-to-text, LLM and text-to-speech pipeline. With a realtime model,
    awaiting it raises ``RuntimeError``. Preemptive generation is off for this task, so each
    answer is judged on the user's finished turn.
    """

    def __init__(
        self,
        action: str,
        *,
        instructions: NotGivenOr[WorkflowInstructions | Instructions | str] = NOT_GIVEN,
        chat_ctx: NotGivenOr[llm.ChatContext] = NOT_GIVEN,
        max_replies: int = 2,
        turn_detection: NotGivenOr[TurnDetectionMode | None] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool | llm.Toolset]] = NOT_GIVEN,
        stt: NotGivenOr[stt.STT | None] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
        llm: NotGivenOr[llm.LLM | llm.RealtimeModel | None] = NOT_GIVEN,
        tts: NotGivenOr[tts.TTS | None] = NOT_GIVEN,
        allow_interruptions: NotGivenOr[bool] = NOT_GIVEN,
    ) -> None:
        if not is_given(instructions):
            instructions = WorkflowInstructions()
        if isinstance(instructions, WorkflowInstructions):
            instructions = instructions.resolve(
                template=INSTRUCTIONS_TEMPLATE, default_persona=PERSONA, action=action
            )

        assert isinstance(instructions, (str, Instructions))  # for type checking
        start_ctx = _spoken_messages(chat_ctx) if is_given(chat_ctx) else NOT_GIVEN
        self._action = action
        self._max_replies = max_replies
        self._earlier_user_messages = _user_messages(start_ctx) if is_given(start_ctx) else 0

        super().__init__(
            instructions=instructions,
            chat_ctx=start_ctx,
            # a reply started on a provisional transcript runs llm_node before the user's turn
            # is final, so the reply limit below could end the task on half an answer
            turn_handling=_migrate_turn_handling(
                turn_detection=turn_detection,
                allow_interruptions=allow_interruptions,
                preemptive_generation=False,
            ),
            tools=[*(tools or []), self._build_record_answer_tool()],
            stt=stt,
            vad=vad,
            llm=llm,
            tts=tts,
        )

    @property
    def action(self) -> str:
        return self._action

    async def on_enter(self) -> None:
        model = self.llm if is_given(self.llm) else self.session.llm
        if isinstance(model, llm.RealtimeModel):
            # A realtime model replies without llm_node, so the reply limit could not hold and
            # the awaiting tool could wait forever.
            if not self.done():
                self.complete(
                    RuntimeError(
                        "ConfirmActionTask needs a speech-to-text, LLM and text-to-speech "
                        "pipeline: a realtime model is not supported"
                    )
                )
            return
        self.session.generate_reply(instructions=ON_ENTER_INSTRUCTIONS)

    async def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: ModelSettings,
    ) -> AsyncIterable[llm.ChatChunk | str | FlushSentinel]:
        # Counted here, not in on_user_turn_completed, so text input counts too.
        replies = _user_messages(chat_ctx) - self._earlier_user_messages
        if replies > self._max_replies:
            self._finish(ConfirmActionResult(confirmed=False, reply=""))
            return
        last = replies == self._max_replies
        # with tool_choice "none" (past the tool-step limit) the pipeline drops any tool call
        can_answer = model_settings.tool_choice != "none"
        if last and can_answer:
            # the last allowed reply must end with an answer, or no later turn would end the task
            model_settings = ModelSettings(
                tool_choice={"type": "function", "function": {"name": "record_answer"}}
            )
        answered = False
        async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):
            if (
                can_answer
                and isinstance(chunk, llm.ChatChunk)
                and chunk.delta
                and chunk.delta.tool_calls
            ):
                answered |= any(c.name == "record_answer" for c in chunk.delta.tool_calls)
            yield chunk
        if last and not answered:
            self._finish(ConfirmActionResult(confirmed=False, reply=""))

    def _build_record_answer_tool(self) -> llm.FunctionTool:
        @function_tool()
        async def record_answer(confirmed: bool, reply: str) -> None:
            """Record the user's answer to the read-back.

            Args:
                confirmed: True only if the user clearly agreed to exactly this action.
                reply: What the user said, in a few words.
            """
            self._finish(ConfirmActionResult(confirmed=confirmed, reply=reply))

        return record_answer

    def _finish(self, result: ConfirmActionResult) -> None:
        if not self.done():
            self.complete(result)


def _user_messages(chat_ctx: llm.ChatContext) -> int:
    return sum(1 for item in chat_ctx.items if item.type == "message" and item.role == "user")


def _spoken_messages(chat_ctx: llm.ChatContext, keep: int = 12) -> llm.ChatContext:
    # Tool calls are dropped: the parent's own call is still waiting for this task's result.
    ctx = llm.ChatContext.empty()
    spoken = [
        item
        for item in chat_ctx.items
        if item.type == "message" and item.role in ("user", "assistant") and item.text_content
    ]
    for item in spoken[-keep:]:
        # same id and time as in the parent, so the merge on return does not add them again
        ctx.add_message(
            role=item.role,
            content=item.text_content or "",
            id=item.id,
            created_at=item.created_at,
        )
    return ctx


PERSONA = (
    "You are only a single step in a broader system, responsible solely for getting the "
    "user's yes or no to one action."
)

ON_ENTER_INSTRUCTIONS = (
    "Ask the user to confirm the action, unless they already agreed to exactly this action."
)

INSTRUCTIONS_TEMPLATE = """\
{persona}

The action: {action}

If the conversation shows that the user already agreed to exactly this action, call \
`record_answer` with confirmed true right away, without asking again.
Otherwise, read the action back in one or two short sentences, with every name, date and \
amount, and ask whether to go ahead.
Call `record_answer` with confirmed true only when the user clearly agrees to exactly this \
action. A backchannel such as "uh-huh" or "mm-hmm", a question, a different request, or a \
change of mind is not agreement: call `record_answer` with confirmed false and what the user said.
Do not perform the action yourself, and do not say that it is done.

{extra}
"""
