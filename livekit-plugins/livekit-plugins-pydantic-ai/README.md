# Pydantic AI plugin for LiveKit Agents

This plugin runs a [Pydantic AI](https://ai.pydantic.dev) agent as the LLM of a LiveKit
`AgentSession`. Tools, retries, structured output and dependencies stay in Pydantic AI, while
LiveKit handles speech, turn-taking and interruptions.

## Installation

```bash
pip install livekit-plugins-pydantic-ai
```

## Usage

Wrap any Pydantic AI `Agent` with `pydantic_ai.LLMAdapter` and pass it as the `llm` of a LiveKit
`Agent`:

```python
from pydantic_ai import Agent as PydanticAgent
from livekit.agents import Agent, AgentSession, JobContext
from livekit.plugins import pydantic_ai

support_agent = PydanticAgent("openai:gpt-5.2", instructions="You help customers with orders.")


@support_agent.tool_plain
def lookup_order(order_id: str) -> str:
    return f"Order {order_id} ships tomorrow."


async def entrypoint(ctx: JobContext):
    session = AgentSession(
        vad=...,
        stt=...,
        tts=...,
    )

    await session.start(
        agent=Agent(
            instructions="Keep answers short, this is a voice call.",
            llm=pydantic_ai.LLMAdapter(support_agent),
        ),
        room=ctx.room,
    )
```

### How it works

- On every turn the adapter converts the LiveKit `ChatContext` into Pydantic AI
  `ModelMessage` history and runs the agent with `run_stream_events()`. Because the history is
  rebuilt from LiveKit's chat context each time, interruptions and other edits LiveKit makes to
  the conversation are reflected automatically.
- Tool calls are executed by Pydantic AI. The `tools` registered on the LiveKit `Agent` are not
  sent to the model; define them on the Pydantic AI agent instead. The calls and results of a run
  are stored on the assistant message LiveKit records for that reply (under
  `pydantic_ai.TOOL_HISTORY_KEY` in its `extra`), and are put back into the history on later
  turns, so follow-up questions can use facts the spoken answer left out. Only calls that
  completed are kept; rejected calls (whose retry prompt holds the invalid arguments) are not.
  The key carries LiveKit's `lk.pii.` marker, so these tool arguments and results are dropped
  from exported chat-item logs when the project has PII redaction enabled.
- LiveKit records an assistant message only for a reply that produced text. When nothing is
  spoken for a run that called tools (for example `output_to_text` returned `""`), the adapter
  keeps that run's tool calls and results itself and adds them back after the request they
  answered on later turns, without any assistant text. They are kept in the adapter's memory,
  separately for each `AgentSession` (the 64 most recent such runs), not in the chat context, so
  they are not carried over when the chat context is serialized or handed to an agent with a
  different `LLMAdapter`.
- The LiveKit `Agent` instructions are forwarded as a system prompt. Pydantic AI
  `system_prompt`s are only added by Pydantic AI when the history is empty, so prefer
  `instructions=` on the Pydantic AI agent for prompts that must apply on every turn.
- A reply requested before the caller has said anything (`generate_reply(instructions=...)` on
  entry) has only system text. Providers such as Anthropic reject a request without a user turn,
  so the adapter adds a neutral `(empty)` user turn after the instructions, as LiveKit's
  Anthropic plugin does.
- Token usage from the run is reported as LiveKit LLM metrics.

### Streaming, output validation and structured output

Text is streamed to LiveKit as it is generated when it is the agent's final answer as-is: plain
`str` output with no output validators and no `TextOutput` function. That keeps
time-to-first-token low.

When the answer can still be rejected or rewritten (an `@agent.output_validator` or an output
function that may raise `ModelRetry`), or when the agent returns structured output
(`output_type=MyModel`, `ToolOutput`, `NativeOutput`, `PromptedOutput`), the adapter waits for
the validated result and speaks it then. A rejected attempt is never spoken.

Structured results are serialized to JSON by default. Pass `output_to_text` to choose what the
caller hears:

```python
class OrderReply(BaseModel):
    spoken_answer: str
    eta_days: int


order_agent = PydanticAgent("anthropic:claude-sonnet-5-5", output_type=ToolOutput(OrderReply))

llm = pydantic_ai.LLMAdapter(order_agent, output_to_text=lambda reply: reply.spoken_answer)
```

### Errors

Errors from the Pydantic AI run are raised as LiveKit errors (`APIStatusError` for provider HTTP
errors, `APIConnectionError` for other provider failures, `APIError` otherwise). They name the
error type, status and retry counts only: messages, bodies and chained exceptions are dropped,
because Pydantic AI validation errors can contain the model's rejected tool arguments, and
LiveKit logs the traceback. A failed run is only retried by LiveKit while none of the agent's
tools and no output tool has been called yet, since a retry runs the whole agent again, output
functions included.

### Preemptive generation and tools with side effects

LiveKit can start generating a reply before the user's turn is confirmed (preemptive
generation, on by default) and discard it if the user keeps talking. LiveKit's own tools only
run once the reply is confirmed, but Pydantic AI runs the agent's tools while it generates the
reply. So for a preemptive reply the adapter holds every function tool call (including MCP and
other toolset tools) and every output function (`ToolOutput(fn)`, `TextOutput(fn)`) until
LiveKit keeps the reply, and never runs them if LiveKit discards it. Text is still generated
ahead of time, so replies without tool calls keep the latency benefit.

Tools that run on the model provider's side (Pydantic AI native tools such as web search) are
executed by the provider during generation and cannot be held. Output validators are not held
either; keep them free of side effects.

### Dependencies and model settings

`LLMAdapter` accepts the `deps` and `model_settings` passed through to every run:

```python
pydantic_ai.LLMAdapter(support_agent, deps=MyDeps(db=db), model_settings={"temperature": 0.2})
```
