# Tools and toolsets

A tool is a function the model can call. A parameter annotated with
`RunContext` receives the run's context (optional, in any position), the rest
are its arguments, and its Google-style docstring feeds the schema.

## Tools on an agent

```python
@scheduler.tool
async def find_appointment(
    ctx: RunContext[PatientContext], last_name: str, date_of_birth: str
) -> str:
    """Find the patient's next appointment.

    Args:
        last_name: as spelled on the patient's file
        date_of_birth: YYYY-MM-DD
    """
    r = await ctx.context.clinic.get("/appointments/next", params={"last_name": last_name, "dob": date_of_birth})
    if r.status_code != 200:
        return "no upcoming appointment"
    ctx.context.appointment = Appointment(**r.json())
    return f"{ctx.context.appointment.when:%A %H:%M} with {ctx.context.appointment.provider}"
```

`@agent.tool` and `@agent.tool(name=, description=, ...)` register a tool on
a module-level agent. `@function_tool` declares a reusable tool function;
`Agent(tools=[...])` takes tools and toolsets built elsewhere.

- Sync or async. Arguments are anything pydantic validates: scalars,
  dataclasses, pydantic models, lists, dicts.
- The return value is what the model reads: a string, a number, a bool,
  `None`, a dataclass or a pydantic model, or lists, tuples and dicts of
  those. Dataclasses and models are serialized the way `Completed` values
  are. Anything else is recorded as an error output.
- Reads per-run data from `ctx.context`, never from module
  globals that change.
- Its name is unique among the run's tools: the agent's and, on a call, the
  session's (`VoiceSession(tools=)`) together. Two different tools sharing a
  name are refused with a `ValueError` (``two tools are named `x`: ...``)
  when the agent runs; neither one shadows the other. The same tool listed
  twice is one tool.

`@function_tool(raw_schema={"name": ..., "description": ..., "parameters": {...}})`
declares a tool from a JSON schema instead of a signature: the function
takes `raw_arguments: dict`, optionally after `ctx`, and validates them itself.

### Retries

Use `ModelRetry` to ask the model to correct a call. `retries=` on the tool
sets its budget; inheritance, resets, defaults and exhaustion follow
[agent retries](agents.md#retries).

```python
@scheduler.tool(retries=3)
async def find_slot(ctx: RunContext[PatientContext], day: str) -> str:
    """Find an open slot on a day."""
    slots = await ctx.context.clinic.slots(day)
    if not slots:
        raise ModelRetry(f"No slots on {day}; ask for another day or try the next weekday.")
    return slots[0].label
```

## Tasks as tools (proposed)

Declare tracked background work with `@task` and expose it to a model with `.as_tool()`.
This replaces `AsyncToolset`; it is a [docs-only design](proposals/a2a-tasks.md), not an
implemented decorator. The task definition creates nothing until invoked. The task's
execution has an owner, stable identity, progress, input requests and a terminal result.

```python
# Proposed API; the task's serializable state/resume contract is still under review.
@task
async def research(ctx: TaskContext, query: str) -> SearchResult:
    ...

agent = Agent(tools=[research.as_tool()])
```

The model calls a business capability rather than a generic task-management tool. The
frontend stays responsive while work runs. Session integration preserves ownership and
delivery across agent handoffs. Local execution shares the existing async-tool machinery;
it does not require an A2A endpoint. A2A exposes the same logical task remotely.

A normal function tool can return `TaskHandle[Output]` to attach work rather than await
its result. Proposed equivalent to `.as_tool()`:

```python
@function_tool
async def investigate(query: str) -> TaskHandle[SearchResult]:
    return await research.start(query=query)
```

The executor validates/checkpoints the conversation attachment and records a started/status
result for the model. Progress, input requests and terminal outcomes then flow to the
conversation's current frontend. The tool invocation finishes; the task continues under
its own execution owner. Returning a running or completed handle attaches existing work,
not a new execution. Restored conversations reconcile status and pending input without
replaying the start. See the [handle contract](proposals/a2a-tasks.md#returning-a-handle-attaches-work).

Ordinary `@function_tool` calls, including async functions, remain usable without tasks.
Calling a tool inside a task does not allocate another task. Completing that tool resolves
its call; the enclosing work decides when its task is complete. A task's `InputRequired`
suspends that same work rather than completing it or starting a replacement.

The [proposal](proposals/a2a-tasks.md#ownership-and-asynctoolset-migration) owns migration,
direct-start handles, durability and long-running execution. Task records do not make
arbitrary Python coroutines restart-resumable. Exact continuation APIs await review.

## Agents as tools

Tools can delegate to another agent directly, through a local agent tool
(`agent.as_tool()`), or through a remote one (`RemoteAgent(...).as_tool()`).
The execution host owns the pending interaction; the tool definition controls
which agents may call it.

## Direct delegation

Call another agent directly when the caller can consume its result within
one invocation:

```python
@main_line.tool
async def quick_balance(ctx: RunContext[CustomerContext], account_number: str) -> str:
    result = await billing.run(
        f"Look up the balance for account {account_number}. Do not ask follow-up questions.",
        context=ctx.context,
    )
    if result.status == "input_required":
        return f"Balance lookup needs more information: {result.question}"
    if result.status == "no_output":
        return "The balance lookup ended without an answer."
    return str(result.output)
```

The outer tool waits for this invocation to finish. Its parent model then
reads the returned tool value. This starts no session frame or persistent
parent-child relationship. To continue the expert directly, the application
must retain its history and supply it to another run.

Tool bodies enforce application prerequisites such as customer verification
before reading protected records or performing an effect. Instructions and the
presence of a tool in the model's tool list do not establish authorization.

Application context can also carry a budget shared by several tools, such as a
remaining transcript-read count. Each tool checks and decrements that budget
before accessing the service. The agent's run loop enforces no application
limit on reads, cost, or external operations. Use
explicit persistence when a budget must span human turns.

## Local agents as tools

A local specialist declares `output_type` and is attached through `tools=`
using `.as_tool(...)`. The parent supplies validated input; the child's accepted
output, validated by its `output_type` and output validators, resolves its
originating call. The child shares the parent's application context, thread and
store, and keeps its own history: the parent's model reads only the result.

The tool works wherever its parent runs:

| Parent | The child | A question the child asks |
| --- | --- | --- |
| `TextSession` or bound `agent.run()` | a local agent context with private history, retained through the binding | the turn ends on it; the next bound request resumes that child. See [text-session execution](text-session.md#local-agents-as-tools) |
| Unbound `agent.run()` | a delegate of the call, run in process | ends the run as `InputRequired`, passed up as asked; use a binding from the first turn when the child must resume on a later request |
| `VoiceSession` | a delegate of the call, run in process, as a remote expert is: the frontend can acknowledge it and the conversation goes on while it works | put to the person, verbatim when the child asked verbatim; their reply resumes the same child, and the call settles when the child does |

A child's read-back passes up verbatim. A bound conversation retains the exact
waiting call; a live voice interaction retains it in memory. A recognized response
reaches that owner, while a side question stays with the frontend. Supplied history
alone cannot resume the child or approve its tool. Cancelling the tool call cancels the
child, which settles before the cancellation propagates. Its model usage counts
once in the parent's (`agent.run()`, `TextSession`), its `agent_run` span nests
under the call's `function_tool` span, and its tools' `ctx.update()` progress
reaches the parent call's. Agent tools nest eight deep outside a `TextSession`
(its `max_depth=` inside one); a deeper call is a tool error.

## Remote agents as tools

A `RemoteAgent` delegates to an agent endpoint using A2A. Expose it through `.as_tool()`,
which returns a toolset holding its one tool, and attach it to the parent. An endpoint in the same codebase is named by
its Python object:

```python
from livekit.agents.a2a import RemoteAgent

import back_office  # defines `eligibility = handler.a2a_session(endpoint=..., description=...)`

front_desk = Agent(
    instructions="Help patients with appointments and insurance eligibility.",
    llm=MODEL,
    tools=[RemoteAgent(back_office.eligibility).as_tool()],
)

session = VoiceSession(llm=REALTIME_MODEL, context=app, thread=ctx.thread)
await session.start(agent=front_desk, room=ctx.room)
```

The endpoint supplies the tool's name (its `endpoint=`) and description. The tool takes
a required `request` argument for the request stated in full, plus optional `task_id`
selection described in [delegation](delegation.md#select-work-through-the-same-tool). The toolset
also holds `cancel_<name>`, which takes only a required `task_id` and cancels that running task
of the remote. Both exist as soon as the agent is built; nothing is fetched when a session starts.

A reference resolves to the endpoint where the worker runs:

| Worker | The call reaches |
| --- | --- |
| `lk agent console` | the worker's own listener on `127.0.0.1`, without authentication |
| registered with LiveKit Cloud (`lk agent dev`, production) | Cloud, in the worker's own deployment, so development calls never reach production |
| registered with a self-hosted LiveKit server | the worker's own listener |

The referenced endpoint must be served by a server in the same process (`server.add(...)`):
the worker warns at startup about any it does not serve, and a call to one fails as a tool
error. The worker decides where its endpoints are reached before it starts its job
processes, which inherit the decision.

An endpoint in another codebase is named by its URL. The tool's name, description and
input schema come from the remote agent card (its `toolName` and `inputSchema` extension
params, its `delegate` skill description), fetched on first use: defining the tool makes no
network call. A `name=` or `description=` given in code wins over the card:

```python
eligibility = RemoteAgent(
    "https://northside.livekit.cloud/agents/eligibility/production/eligibility",
    name="eligibility",
    description="Checks a patient's insurance eligibility for a visit.",
)
```

`RemoteAgent(endpoint | url, *, id=None, name=None, description=None, token=None, conn_options=None)`
takes `name` and `description` to override the endpoint's or the card's. It accepts the same [connection policy](models.md#connection-options)
as `AgentClient`. A failed call is a tool error the parent model can answer around; it does
not end the session.

`id` identifies this configured remote in `SessionState.remote_agents` and frontend event
eligibility. It defaults to the canonical endpoint URL. Renaming a tool does not change that
identity. When two configurations use the same URL with different credentials, give them
distinct IDs, such as `id="flights_personal"` and `id="flights_business"`. An ID grants no
access; the endpoint and current credentials are checked independently. Conflicting live
configurations cannot reuse one ID.

The remote service owns its history, application data, approval behavior,
and completion contract. Local agent-tool options such as `chat_history`,
`merge_chat_ctx`, and `needs_approval` do not configure the remote tool.

`VoiceSession` owns live presentation and response correlation without a TextSession.
A bound Agent.run or TextSession uses the same conversation-wide remote state for backend
execution. The remote service retains its own private history. The
[delegation guide](delegation.md) owns frontend behavior, response recognition, remote task
selection, progress/exact delivery, cancellation and recovery.

The adapter handles connection lifecycle, authentication and A2A correlation. One remote
can have multiple tasks/contexts or return a direct Message. A bound conversation journals
original SDK requests, responses and errors before exposing normalized progress and results.
Copied model history is not continuation authority; resumption uses native state selected by
`context=store.bind(...)`. Application field saves remain explicit.

When the caller holds
[explicit authority](protocol/a2a.md#delegation-and-conversation-data) to share
its thread with the endpoint, the adapter sends the thread so the remote agent
keeps its own partition in the caller's thread. Each call reads the endpoint's card for its
`capabilities.extensions`, which is only a capability hint and grants no access. Other A2A endpoints
retain their own remote context.

See [A2A](protocol/a2a.md) for the wire protocol and authentication rules.

## Configuring an agent tool

`agent.as_tool(...)` exposes the agent to a parent model through `tools=`.

| Parameter | Meaning |
| --- | --- |
| `tool_name` | Name the parent model uses to call the tool |
| `tool_description` | Explains when the parent should select this specialist |
| `parameters` | Dataclass or Pydantic model defining the parent's tool arguments |
| `needs_approval` | Requires human approval before starting the requested child invocation |
| `chat_history` | `"fresh"` starts from the tool input; `"fork"` also copies the parent history |
| `merge_chat_ctx` | In a `TextSession`, `True` returns the child's visible dialogue alongside its typed result; `False` returns only the result. Elsewhere the child has no dialogue of its own to return |

The framework validates the parent-provided arguments against `parameters`
before starting the child. These arguments become the child's task input.
The child's `output_type` defines its final result. The child shares the
parent's application context; for a different one, write a tool that calls
`child.run(..., context=...)` itself.

History selection and merging are independent. For example,
`chat_history="fork", merge_chat_ctx=False` lets a specialist use the
parent conversation while returning only its accepted result.

## What a tool returns

| Return or raise | What happens |
|---|---|
| a value | the model reads it and continues; `None` follows the mode-specific rule below |
| `TaskHandle[Output]` (proposed) | attach observation/input routing to the conversation, record a started/status result, and deliver later task events independently; do not serialize the handle as an ordinary tool value |
| `ToolResult(output, reply_required=False)` | the output is recorded; the call asks for no reply |
| `ToolResult(text, verbatim=True)` | supplies exact text to the framework's output path; the model receives a separate-delivery note and continues, or the turn ends there with `reply_required=False`; see [human input](#human-input) |
| raise `ToolError(message)` | the model reads the message as an error output and continues |
| raise `ModelRetry(reason)` | the model reads the reason and calls again, within the tool's [retry budget](#retries); the same in `agent.run()` and on a call |
| raise `StopResponse()` | the call is answered with nothing and asks for no reply; `run()` ends the turn with `status="no_output"` |
| any other exception | logged; the model reads "An internal error occurred" |
| `InputRequired(question)` | the turn waits for the person; see [human input](#human-input) |
| `Working(message=None)` | the call waits on another system: nothing reaches the person, the model reads `message` (else `working`) and no reply is asked |
| `Failed(error)`, `Rejected(reason)` | the model reads the text as an error output and replies |
| `Completed(value)` | An ordinary agent tool returns its call output; a VoiceTask tool completes its live interaction with the validated typed value. See [custom voice tasks](voice-tasks.md#authoring-a-custom-voicetask). |

In direct runs and `TextSession`, `None` is a tool value and the model
continues. On a call, an ordinary tool returning `None` records its output
without requesting a follow-up reply. Use `ToolResult` to choose reply
behavior explicitly.

## Human input

Empty or whitespace-only input leaves a pending requirement open; silence does not answer a
question or consume an approval read-back.

```python
@fnol.tool
async def request_photo(ctx: RunContext[LossContext]) -> InputRequired:
    """Ask the policyholder for a photo of the damage."""
    return InputRequired("Could you send a photo of the damage? A wide shot and a close-up.")
```

The tool finishes with its question recorded as its outcome. The invocation
returns a result with `status="input_required"` and `question`. Questions use the text stream's
delivery boundary; a transport exposes the final question without wording it again.
Bound conversations retain their input state through the store, while application fields
still use explicit saves. See [response routing](text-session.md#responses-to-requests-for-input)
and [persistence](persistence.md).
`InputRequired` accepts the question, `verbatim=False` and a per-question `required` attribute;
it does not accept a tool to invoke with the person's next message.
[Question requirements](delegation.md#question-requirements) defines `required`, its propagation
and the unspecified default. Reminder and refusal behavior belongs to the application.

### Wording and verbatim

The agent facing the person words what reaches them.

| | The agent facing the person | A run another agent asked |
|---|---|---|
| `InputRequired(question)` | asks in its own words: one model request with no tools in text, a `generate_reply` on a call | passes the question up as written; the agent facing the person words it |
| `InputRequired(question, verbatim=True)` | asks it exactly as written: the turn's reply in text, `say()` on a call | passes it up flagged `livekit/verbatim`; asked as written at the end |
| `ToolResult(text, verbatim=True)`, `Completed(value, verbatim=True)` | supplies exact text for separate framework delivery; the model reads `exact text supplied for separate framework delivery: ...` and continues, unless `reply_required=False` ends the turn there | the same, and the exact text leads the answer, flagged `livekit/verbatim` |

A run is another agent's when its turn's messages carry
`livekit/kind: delegation`. A handler without a model asks as written. `result.verbatim` is the part of the answer or the question
that was exact; the door puts it on the task as `livekit/verbatim`, and the
delegate delivers that part as written and hands the rest to its model.
A read-back from `needs_approval` is verbatim.
The model-facing note records supplied text, not successful delivery. It cannot establish
perceived conversation history. Output and playout receipts own that evidence; an output
failure does not turn an already completed business effect into a retryable tool call.

Human input is matched to a specific presented request before being reserved
as its response. A side question or new topic can be handled while the
request remains open. A matched local response continues the owning agent
context; its next invocation reads the response and chooses its next tool or
question. A matched remote response continues its recorded A2A task/context.
The asking tool has already finished; the framework does not resume its
Python coroutine or automatically call it again by name.

A conversation tool that returns `Failed(error)` or `Rejected(reason)`
records the text as an error output and the model replies to it.
`Completed(value)` from an ordinary agent tool is that call's output. Inside
a `VoiceTask` tool, it completes that live task and returns its validated result
to the waiting frontend caller. See [custom voice tasks](voice-tasks.md#authoring-a-custom-voicetask).
An agent completes when its final output is accepted. The handler delivers the
returned framework outcome to the transport.

Text task correlation is defined by the [A2A answer contract](protocol/a2a.md#answering-a-task).
`TextSession` records backend frame continuation; `VoiceSession` owns frontend
expert questions and reply routing. Neither path resumes the Python body of
a tool that already returned `InputRequired`.

## Approval

`needs_approval=` configures the same framework approval gate on
`@agent.tool`, `@function_tool`, and `agent.as_tool(...)`. The gate runs
before the tool body or child agent starts. Approval is bound to the exact
tool invocation and its validated arguments (after defaults and validation);
changed arguments require approval again. Each approval is consumed once: a
later call, even with identical arguments, asks again. The model cannot grant
approval through a tool argument.

For an agent tool, the session retains the pending invocation in its state.
See [approval persistence](text-session.md#approval)
for bound execution and manually saved snapshots.


```python
@clinic.tool(needs_approval=True)
async def cancel_appointment(ctx: RunContext[PatientContext], date: str) -> str:
    """Cancel the patient's appointment on a date.

    Args:
        date: the appointment's date
    """
    ...
```

A tool declared with `needs_approval=True`, on `@agent.tool` or
`@function_tool`, does not run when the model calls it. The call asks the
person instead, as a verbatim `InputRequired`:
`Please confirm: Cancel the patient's appointment on a date (date='Monday'). Yes or no?`,
the first sentence of the docstring and the arguments. The person's recognized response is
delivered to the agent that owns the read-back, while the original waiting outcome stays
recorded on the call.

Approval is held by the framework. The tool's schema has no parameter for
it, and the body runs only for a repeat of the same call, with the same
arguments, made after the person answered its read-back. A first call, a
call with other arguments, or a second repeat asks again. The calls carry
`lk.approval` (`asked`, `granted`) in `FunctionCall.extra`, with
`lk.approval_identity`, the canonical form of the validated arguments the call
was decided on. A granted call records `lk.approval_source`, the canonical call item of
the read-back it consumed. Independent matched read-backs keep separate grants, even
when they use the same tool or validated arguments. The conversation owner admits a response to that exact read-back;
history alone cannot provide that admission. The model receives a private framework
observation with the person's response and how to proceed; answer correlation does
not itself approve or invoke the operation.

A raw-schema tool takes `needs_approval=` too:
`function_tool(fn, raw_schema=schema, needs_approval=True)`. Its call is identified by its
arguments as sent, since there is no signature to validate them against: a repeat that spells
a value differently asks again. A read-back function takes the tool's own parameters,
`raw_arguments` included.

`needs_approval=` also takes a read-back function. It takes the tool's
own parameters, the context and a method's `self` included, and returns the
question; it may return an `InputRequired` instead, for a detail that is
missing before there is anything to approve:

```python
async def read_back(ctx: RunContext[PatientContext], slot_id: str, email: str | None = None) -> str | InputRequired:
    slot = await open_slot(ctx, slot_id)
    if (email := email or ctx.context.email) is None:
        return InputRequired("What email address should the confirmation go to?")
    return f"Please confirm: {spoken(slot.start)}, confirmation to {email}. Yes or no?"

@backend.tool(needs_approval=read_back)
async def schedule_appointment(ctx: RunContext[PatientContext], slot_id: str, email: str | None = None) -> str: ...
```

### Checking the answer

The gate grants the repeat of an answered read-back; the model decides to repeat it from the
person's words. `needs_approval=ApprovalCheck(...)` adds a check before the body runs: a model
reads the read-back, the person's reply to it, the end of the conversation and the call's
exact validated arguments, and answers
`{"agreed": bool, "values_match": bool, "mismatch": str}`. The body runs only when both are
true:

```python
from livekit.agents import ApprovalCheck, inference

@clinic.tool(needs_approval=ApprovalCheck(llm=inference.LLM("openai/gpt-4.1-mini"), timeout=10))
async def cancel_appointment(ctx: RunContext[PatientContext], date: str) -> str: ...
```

A call the check holds does not run and settles as a tool error that tells the model why: the
person did not agree, which value differs from what was read back and agreed, or that the
answer could not be checked (an error, a timeout, or an answer that is not the JSON asked
for). Its answer is spent, so calling the tool again asks the person again. The granted call
records the result in `FunctionCall.extra` as `lk.approval_check`: `agreed`, `not_agreed`,
`values_differ` or `failed`. `ApprovalCheck(read_back=...)` takes a read-back function,
`instructions=` replaces the checking model's instructions and `turns=` sets how many of the
conversation's last messages it reads. Without a check, the gate is unchanged.

`ApprovalCheck(policy=...)` also checks the change against a policy at the moment it is about
to run. The checking model then reads the policy text and the outputs of the run's earlier tool
calls, most recent first, up to `tool_results_chars` characters (6000 by default; read-backs
waiting for an answer and tool errors are left out), and adds
`{"policy_ok": bool, "policy_reason": str}` to its answer. The body runs only when `agreed`,
`values_match` and `policy_ok` are all true. A change the policy does not allow settles as a
tool error saying it was not run because of the policy, with the rule the model named, and
records `lk.approval_check` as `policy_not_met`. An answer without `policy_ok` cannot be
checked. Without `policy`, the check reads neither and answers as before:

```python
check = ApprovalCheck(llm=inference.LLM("openai/gpt-4.1-mini"), timeout=15, policy=POLICY_TEXT)
```

### Approval behind an A2A endpoint

A tool with approval can run in a backend agent reached over A2A. Its read-back is the
endpoint's input request, which the frontend presents like any other question. The answer
grants the repeat only when the endpoint's handler runs a bound conversation with response
routing, `agent.run(ctx.message, context=ctx.store.bind(), delegation=...)`, so that the
conversation owner admits the next message in the context as the answer to that read-back.
A handler that runs `agent.run(ctx.message, message_history=ctx.message_history)` has no
owner to admit the answer: history alone grants nothing, and each repeat asks again.

## Toolsets

A `Toolset` is a group of tools with an id, defined once and attached to any
agent through `tools=`:

```python
from livekit.agents import RunContext, function_tool
from livekit.agents.llm import Toolset
from livekit.agents.llm.mcp import MCPServerHTTP, MCPToolset

class Cards(Toolset):
    def __init__(self) -> None:
        super().__init__(id="cards")

    @function_tool
    async def card_status(self, ctx: RunContext[MemberContext], last_four: str) -> str: ...

    @function_tool(needs_approval=True)
    async def block_card(self, ctx: RunContext[MemberContext], last_four: str) -> str: ...

rewards = MCPToolset(id="rewards", mcp_server=MCPServerHTTP("https://mcp.rewards-partner.example/"))

member_services = Agent(..., tools=[Cards(), rewards])
```

| Class | What |
|---|---|
| `Toolset(id=, tools=)` | a group of tools; a subclass adds its `@function_tool` methods |
| `toolset.filtered(predicate)` | the toolset's tools for which `predicate(tool)` is true, as a toolset that sets up and closes with it: `rewards.filtered(lambda tool: tool.info.name != "close_account")` |
| `task_fn.as_tool()` (proposed) | exposes declared tracked work; session ownership preserves work across handoffs; replaces `AsyncToolset` after migration |
| `MCPToolset(id=, mcp_server=, tool_options=, idle_timeout=60)` | an MCP server's tools, `MCPServerHTTP(url)` or `MCPServerStdio(command, args)`; `idle_timeout` is the seconds its connection stays open after its last run; the implementation must remove its `AsyncToolset` inheritance during migration |
| `MCPServerHTTP(url, *, headers=, auth=, init_timeout=5, read_timeout=300, request_timeout=30)` | an MCP server over Streamable HTTP; `headers` a dict and `auth` a bearer token, or either a function of the run's `RunContext` |
| `MCPServerStdio(command, args, *, env=, cwd=, init_timeout=5, request_timeout=30)` | an MCP server run as a child process, restarted if it exits |
| `MCPToolOptions(retries=, flags=, on_duplicate=, duplicate_scope=, report_progress=, timeout=)` | one MCP tool's options, keyed by tool name in `tool_options`; `report_progress` turns the server's progress into `ctx.update()`, `timeout` replaces `request_timeout` for that tool |

No MCP wait is unbounded, so a slow or dead server never holds a call or a run:
`init_timeout` bounds connecting, the handshake and listing the tools; `request_timeout`
bounds one request that receives neither a reply nor progress, each progress message restarting
it (`None` removes the limit); `read_timeout` bounds an idle HTTP reply stream. A tool call
that the caller stops awaiting is cancelled on the server; one an interruption leaves running
is cancelled there when the interruption's 5 second bound passes. A lone
text result reaches the model as its text; other content as its JSON blocks.

A lost connection, or a stdio server that exited, reconnects on the next listing or call.
While reconnecting keeps failing, attempts back off from one second to thirty and calls in
between fail at once as a tool error the model can answer around. A server that cannot be
reached at `setup()` leaves its `MCPToolset` without tools instead of failing the activation
or the run; the toolset keeps listing again in the background at that backoff while it is in
use, and a later run or activation gets the tools once the server answers. One listing runs at
a time. Once listed, the tools stay available through a later outage. The connection stays
open for `idle_timeout` seconds (a minute, `MCP_IDLE_CLOSE_SECONDS`, by default) after the
toolset's last run, so the next run reuses it; the last run's end stops a background retry,
cancelling its listing. Once that time passes the toolset drops its tools and closes the connection, and the next `setup()`
connects and lists again. A server that announces its tools changed
(`notifications/tools/list_changed`) is listed again by the next `setup()`, so the next run, or
on a call the next agent activation, sees the new tools; the tools never change during a reply.

Elicitation, a server asking the person a question during a tool call, is not supported yet:
the client does not advertise it, and a server that asks anyway is answered `decline` at once,
so the call goes on without the answer. Sampling and roots are not supported either.

Credentials can come from the run, as a backend serving many users needs:

```python
rewards = MCPToolset(
    id="rewards",
    mcp_server=MCPServerHTTP(url, auth=lambda ctx: ctx.context.rewards_token),
)
```

Each run, and on a call each call, connects with its own credentials, resolved once from its
`RunContext` (in a `TextSession`, the request's context). Runs whose credentials are equal share
one connection; runs with different ones never do. A changed token, refreshed in the context
during a call, reconnects before the next request, so a long call survives it. The functions
must not block. This is `Toolset.for_run(ctx)`, which returns the toolset a run uses: the
toolset itself unless, as here, its tools depend on the run.

A toolset connects per run of the agent: `setup()` when the agent's
activity starts, a call or a run, and `aclose()` when its last using activity
ends. Concurrent runs sharing a toolset share its connection; one run finishing
does not close it beneath another. An `MCPToolset` connects to its server and
lists its tools in `setup()`.
Toolsets passed to `VoiceSession(tools=)` live for the whole call.
Setup failure, other than an unreachable MCP server, aborts initialization in both text and voice. Successfully acquired
resources, including nested toolsets, close before the error reaches the caller;
the failed toolset's own `aclose()` is not called. A failed agent activation does
not replace the active voice agent with a partially initialized one.

Runtime clients in application context are supplied per run; see
[context.md](context.md).

## On a call

Tools that run while the agent speaks have options that only matter on a
call: `flags=ToolFlag.IGNORE_ON_ENTER`, which withholds the tool from replies
generated inside the agent's `on_enter`, and `on_duplicate=` with
`duplicate_scope=` for a call made while the same tool is still running
(`"allow"`, `"reject"`, `"replace"`, or `"confirm"`, which asks the model to
call again to confirm). The `DuplicateScope` is `"name"` (any running call of the
tool) or `"name_and_args"` (one with the same arguments). See
[voice-session.md](voice-session.md).

What the model reads around these calls comes from templates set with
`Agent(tool_handling={"async_options": {...}})`, a `ToolHandlingOptions` whose
`async_options` is an `AsyncToolOptions` (both exported from `livekit.agents`).
The current implementation lets `AsyncToolset(tool_handling=)` override them for its
own tools. The proposed task API preserves per-tool handling and duplicate policies
through task/session integration before removing that class; exact option placement
is part of [migration review](proposals/a2a-tasks.md#ownership-and-asynctoolset-migration).
The most specific configured template wins:

| Template | Rendered for | Arguments |
|---|---|---|
| `update_template` | a `ctx.update(message)`, as the model reads it | `function_name`, `call_id`, `message` |
| `duplicate_reject_template` | a call `on_duplicate="reject"` refused | `function_name`, `fnc_calls_json`, `fnc_calls_text` |
| `duplicate_confirm_template` | a call `on_duplicate="confirm"` asks the model to repeat | `function_name`, `fnc_calls_json`, `fnc_calls_text` |
| `reply_at_tail_template` | the deferred reply to background results, when the agent has not spoken since | `call_ids` |
| `reply_maybe_covered_template` | the deferred reply, when newer items followed the results | `call_ids` |

Each is a `str.format()` template or a callable taking the arguments (for
`update_template` an `UpdatePromptArgs`, for the duplicate templates a
`DuplicatePromptArgs`, for the reply templates a `ReplyPromptArgs`) and returning the text; an unset
template keeps the framework's text. The deferred
reply reads the templates of its latest result's tool.

A tool whose result is a question for the person returns
`InputRequired(question)`: the agent facing the person asks it in its own
words, or exactly as written with `verbatim=True`. Responses follow the
correlation and continuation rules in [human input](#human-input). Remote
input keeps its task/context identity; see
[multi-agent composition](agents.md#working-with-other-agents).

## Prebuilt tools

`livekit.agents.beta` holds ready-made tools:

| Name | What |
|---|---|
| `EndCallTool(extra_description=, delete_room=, end_instructions=, ignore_on_enter=, on_tool_called=, on_tool_completed=)` | a toolset whose `end_call` tool ends the call after the agent's goodbye; the callbacks receive a `ToolCalledEvent` and a `ToolCompletedEvent` |
| `send_dtmf_events` | a tool that sends keypad (DTMF) tones on the call |
| `ToolSearchToolset(id=, tools=, max_results=, search_strategy=, search_description=, query_description=)` | keeps a large tool collection out of the model's context: one `tool_search` tool loads the tools a search finds; the `*_description` arguments reword the tool and its query parameter for the model |
| `ToolProxyToolset(id=, tools=, ..., search_description=, query_description=, call_description=)` | the same collection behind two fixed tools, `tool_search` (returns schemas) and `call_tool`, so the tool list never changes |
| `SearchStrategy`, `SearchItem` | the search the two toolsets run (`build_index`, `search`, `cleanup` over `SearchItem`s); `BM25SearchStrategy(k1=, b=)` is the default, `KeywordSearchStrategy` a simpler one |

## Idempotency

A tool may run again after a retry. Use a stable business-operation key for external effects and enforce it in
the authoritative service. A tool-call ID identifies a repeated invocation,
but a model retry can create a new call ID for the same business action.
