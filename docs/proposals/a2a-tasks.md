# Tasks and conversational A2A

Docs-only design for review. Implementation starts after approval. This proposal owns the
target task API and lifecycle; linked guides identify the existing behavior it replaces.
The decorator, handle and client changes below are proposed APIs, not available exports.

## Purpose and decisions

A task lets the frontend know that someone owns unfinished work: it is running, needs input,
or has finished. The frontend can keep listening, handle side conversation, route answers,
inspect progress and cancel selected work. A task is useful independently of an A2A transport.

- Replace `AsyncToolset` as the public background-work API with `@task` and `.as_tool()`.
- Use the existing async-tool execution and conversation coordination machinery. Do not add
  a second scheduler or make local work call an HTTP endpoint.
- Support ordinary conversation and function tools without creating tasks.
- Keep one logical task identity across input requests, worker attempts and A2A exposure.
- Persist task state independently of frontend, HTTP connection and Python coroutine lifetimes.
- Design for work lasting weeks; ship that guarantee only with an independent runner, durable
  wakeups, appropriate retention and a defined deployment compatibility policy.

## Authoring and starting work

Illustrative authoring surface:

```python
from livekit.agents import Agent, TaskContext, task

@task
async def research(ctx: TaskContext, query: str) -> SearchResult:
    # Browser and model operations belong to this unit of work.
    ...

agent = Agent(tools=[research.as_tool()])
handle = await research.start(query="Find the cancellation policy")
```

The decorator declares work; it creates nothing at import time. `start()` or an invocation
through `.as_tool()` starts an execution and obtains a stable task ID. `start()` returns a
handle rather than waiting for the business result. Exposing a task as a tool validates its
business arguments and starts the same kind of execution; the frontend remains responsive.
`.as_tool()` uses the same contract as a function tool that starts work and returns its
`TaskHandle`: returning the handle attaches that work to the calling conversation.
The model does not choose IDs or emit lifecycle events. Ordinary functions that happen to
be async remain ordinary tools unless explicitly declared or wrapped as tasks.

The handle supports observing status/progress, awaiting a terminal result, supplying input
for a recorded input request and cancellation. Reading or detaching a handle does not start,
restart or cancel business work. Exact handle method names and direct-start owner arguments
remain review decisions. Starting outside a managed session requires an explicit execution
owner and storage policy; it must not silently create an unowned background coroutine.

Task execution uses a task context with application dependencies, progress reporting, task
identity and serializable continuation state. Host bindings preserve context/output types.
The exact state declaration and resume signature are unresolved; the example above does
not imply arbitrary Python locals or a browser connection survive restart.

### Returning a handle attaches work

A function tool can return a handle instead of waiting for the task's result. Proposed API:

```python
@function_tool
async def investigate(query: str) -> TaskHandle[SearchResult]:
    return await research.start(query=query)
```

The managed tool executor recognizes `TaskHandle` as a framework result, not an arbitrary
value to serialize. Validate task access and checkpoint an attachment between conversation,
originating tool call and task before acknowledging that work started. The model receives a
useful started/current-status representation, not the Python object or its credentials.
The originating tool call resolves with that attachment; later task events arrive through
the conversation coordinator rather than holding its model turn open until completion.

`research.as_tool()` is the shorthand for validating arguments, starting work and returning
its handle through this same path. There is no separate task-tool scheduler. Returning an
existing handle attaches that same work; returning a completed handle presents its current
terminal result without starting another task. Starting from application code alone does
not attach a conversation: the caller can observe the handle independently or explicitly
attach it through a supported managed boundary. Exact non-tool attachment API is undecided.

An attachment subscribes the conversation to authorized task progress, input-required,
completed, failed and canceled events. The current frontend and permitted UI can observe
them. An agent handoff changes the presenter, not the attachment. Receiving an update does
not automatically trigger speech or an LLM call: the coordinator may batch/deduplicate
progress, respect speech scheduling and surface relevant outcomes. Pending questions and
terminal results must remain represented even when no live presenter is attached. Internal
executor logs and private tool data are not automatically frontend updates.

Attachment is observation and input routing, not execution ownership. The durable task
runner continues to own work. Closing a frontend detaches live presentation without
canceling the task or deleting its durable reference. Explicit cancellation remains a
separate authorized operation. An unbound direct tool invocation without a conversation
owner can return a handle for its caller, but cannot promise automatic frontend delivery.

Persist task references, originating calls, observed revisions/cursors and pending-input
identity. Restore by reconciling the task snapshot, then subscribing to later updates.
Replay depends on the chosen retention contract; do not promise all historical progress
is retained. Reattaching the same task in one conversation must not duplicate subscriptions,
announcements or answer consumption. Retain multiple originating call references if needed.
Different authorized conversations may observe the same task without becoming execution
owners; answer reservation/validation must prevent consuming one pending input twice.

A crash after start but before handle return must recover the same accepted task through
its start receipt/origin correlation rather than blindly launch another. A crash after
attachment must recover its subscription and pending questions. Task completion racing
attachment must be caught by snapshot/event reconciliation. Exact cursor transport and
start/attachment transaction boundaries remain implementation review decisions.

### Ownership and AsyncToolset migration

Tasks exposed in `VoiceSession(tools=[...])` or a text conversation retain their work identity
when the active agent changes. Progress, questions and results reach the conversation owner
and are presented by the current frontend. The caller's originating tool-call ID remains
separate from the task ID. A speech interruption, handoff or observer disconnect does not
implicitly cancel business work. Session close detaches presentation; persistent work is
retained by its execution owner and unpersisted work is settled explicitly.

Preserve async-tool duplicate policies, progress/result delivery, exact wording, cancellation,
and per-tool handling configuration. `Toolset` remains for grouping/filtering capabilities.
Move the ownership/configuration currently supplied by `AsyncToolset` into task/session
integration before removing that class and its exports. `MCPToolset` must stop depending on
`AsyncToolset`; imported MCP tools remain ordinary tools unless deliberately wrapped as work.
No automatic task per imported tool. No promise that existing arbitrary tool bodies become
resumable merely by changing their decorator.

## Lifecycle and input

| Event | Task behavior |
| --- | --- |
| Accepted start | Persist `submitted` before acknowledging its task identity |
| Execution claim | Enter `working`; record a separate attempt and fenced owner |
| Progress | Publish an update on the same task; no new task |
| `InputRequired(question)` | Persist the question and continuation, enter `input-required`, release execution resources |
| Validated answer | Record the input once and schedule that same task for continuation |
| Final return / `Completed(value)` | Persist accepted output and enter `completed` |
| Failure or rejection | Persist the explicit terminal outcome |
| Explicit cancellation | Settle through the owner; prevent stale attempts from publishing success |

Use A2A's existing task states when exposed remotely, including `auth-required` for supported
authentication interruptions. Timer/external-event waits need internal scheduling records,
not invented A2A task states. A terminal task cannot reopen. Task completion does not assert
that a benchmark was passed or that every attempted external effect succeeded.

An ordinary function tool completing only resolves that invocation. A task can call many
tools and invoke agents before producing its terminal result. An agent turn completing is
not automatically completion of a larger task: the task's execution/adapter owns that decision.
Propagate native pending input and approval state before considering an application result.

Input has a destination and occurrence identity. A side question does not answer a pending
question. An explicit task ID selects work but does not itself establish consent or answer
correlation. Never invoke a completed tool again merely because a human replied. Persist
accepted input before dispatching continuation, and preserve existing approval validation.

## Messages and A2A exposure

[A2A permits message-only, task-generating and hybrid agents](https://a2a-protocol.org/latest/topics/life-of-a-task/).
Hybrid behavior is the target: conversation defaults to Messages; declared/delegated tracked
work uses Tasks. A saved conversation is possible without a task. A slow model response,
tool call or ordinary question does not on its own create tracked work.

| Endpoint outcome | Without tracked work | With an existing task |
| --- | --- | --- |
| Plain answer / normal completed `RunResult` | Message | Complete the task when this is its final result |
| Conversational question as text | Message | Explicit input outcome is needed to enter a waiting state |
| `InputRequired` | Promote once to an input-required task | Suspend the existing task |
| Explicit handler `Completed`, `Working`, `Failed`, `Rejected` | Request task semantics and create the task | Transition that task |
| Declared task invocation | Create/acknowledge its task | Existing work can invoke separate child work only explicitly |

These are endpoint mappings, not reinterpretations of ordinary tool return values. Creation
is idempotent for the same accepted request and continuation. Do not create an outer transport
task and a second inner task for the same exposed execution. A separately invoked child task
has an explicit relationship; ordinary calls and local agent frames need no A2A task of their own.

Once an exchange commits to a task, its wire responses retain that task identity. A later
message explicitly targeting it continues it while nonterminal. Unaddressed conversation
stays with the current agent unless routing identifies an answer to pending work. It does
not automatically create a replacement task or complete/merge the waiting one.

`RemoteAgent` accepts either Messages or Tasks. A direct Message stays a Message; clients
must not synthesize a completed task. `Reply.task_id` and execution-context task identity are
optional until tracked work is accepted; thread/context identity exists independently.
The declared task's identity is the identity exposed over A2A.

Standard task status/artifact events require a task ID. Ordinary Message responses may be
buffered; standard A2A does not supply generic taskless token-delta events. Do not publish
a final Message and later retroactively promote that response. Client compatibility and
streaming-before-promotion need explicit migration handling before enabling hybrid behavior.

## Durability and deployment

Durable task metadata is necessary but insufficient. Persist task input, serializable
continuation state, pending input, output, wakeup conditions and execution ownership. A worker
claims ready work, runs a bounded attempt, checkpoints a continuation or terminal result and
releases its claim. Waiting work holds no worker, lease, HTTP stream or Python stack open.

Native agent tasks can reconstruct execution from saved conversation state and explicit
outcomes. Custom functions require a defined recovery contract. Prefer explicit saved state
and re-entry as the initial direction; do not silently replay arbitrary Python from the top.
Decide the resume/state API before implementing general durable functions. Until then, do not
describe an arbitrary decorated coroutine as restart-resumable.

Browser work retains a recoverable session reference or reconstructs the browser from saved
state; live SDK objects and websocket connections are not serialized. External writes require
operation-specific idempotency, including a crash after the effect but before its checkpoint.
Task IDs and request deduplication do not establish exactly-once business effects.

Week-long work needs a runner independent of the voice/request worker, durable timers/event
delivery, restart reconciliation, retention beyond the work duration, and authorized inspection,
input and cancellation. Thread expiry must not silently destroy pending tasks; pin retention
or reject incompatible TTLs. Completion must not depend on someone keeping a frontend open.

Persist a handler/state version for pending work. Deployment must retain compatible handlers
or migrate state explicitly; never blindly resume old task state with incompatible new code.
A stable task API does not remove deployment-version obligations. The exact version registry,
migration and old-version retirement mechanisms remain design decisions.

## Tool activity and frontend UI

Returning a handle attaches task updates to the conversation; a permitted frontend UI
can render that work's status independently of whether the speaking agent announces it.
Do not confuse those task updates with every internal tool or execution event.

Tool activity carries context, run and call IDs, plus an optional task ID. A UI can display
started/progress/ended activity without a task, and task cards for work that has a lifecycle.
Promotion preserves prior call IDs and must not replay events as new invocations.

Today tool calls/results enter history and `tool_execution_updated` journal events, while the
public A2A stream exposes task progress/artifacts. The raw journal is admin-only. A public
tool feed must be authorized and filtered to application-approved presentation fields; it
must not expose private agent histories or raw arguments/results by default. Choose a
conversation transport or negotiated extension with defined reconnect behavior. Do not
fabricate tasks for spinners or emit task events without task IDs.

## Tau backend and imported agents

Tau supplies the user simulator, environment tools and evaluator. Its scenario `Task` is not
our runtime task. Our frontend delegates observed customer work; the backend owns that task
and invokes unchanged Tau domain tools inside it. Frontend chat creates no backend work.

Our backend is a native Agent configured with Tau policy/tools. Replace the synthetic
`ask_customer` tool with structured output on that agent's final response:

```python
class BackendReply(BaseModel):
    status: Literal["input_required", "completed"]
    message: str

backend = Agent(
    instructions=policy,
    llm=model,
    tools=domain_tools,
    output_type=BackendReply,
)
```

The endpoint first preserves any native noncompleted `RunResult`, including nested pending
input/approval state. For a completed invocation, map `result.output.status` to
`InputRequired(result.output.message)` or `Completed(result.output.message)`. Bind/save the
conversation before exposing a waiting outcome, then continue the same task after an answer.
This configures our agent, not Tau's simulator, tool schemas or environment execution.

An unchanged imported Tau agent returns assistant messages/tool calls without a general
waiting-versus-completed signal. Its adapter can preserve conversational behavior as Messages,
or integrate an explicit lifecycle signal for tracked work. Do not classify prose by question
marks or infer completion from a successful tool call. Do not use hidden user instructions,
reference actions, stop decisions by the simulated user, or rewards to guide backend reasoning.
Harness termination can close a benchmark-execution record, but is not proof of business success.

## Implementation and review gates

1. Agree the task context/state and handle APIs, direct-start owner and versioning contract.
2. Implement shared decisions in Rust/ABI and reuse async-tool execution in host bindings.
3. Separate request receipts/runs from task creation; add hybrid A2A and Message-or-Task clients.
4. Integrate session ownership, input routing, frontend presentation and reconnect semantics.
5. Migrate AsyncToolset/MCPToolset behavior and callers, then remove the obsolete exports.
6. Apply structured outcomes to the Tau backend without changing domain tools or evaluator access.
7. Add independent redispatch, wakeups, retention and migrations before promising week-long work.

Review must settle the exact resume/state API, tool-event transport, direct-start ownership,
and migration from immediate task acknowledgement. The agreed direction is not permission to
implement before this docs PR is approved.

Acceptance cases cover taskless chat/tools, explicit/implicit creation, agent handoff,
same-task input across workers, side conversation, concurrent tasks, direct-message peers,
retries before/after promotion, worker loss, cancellation races, browser resource recovery,
observer disconnect, retention, deployment migration and private-history isolation.
Handle coverage includes new/running/completed returns, duplicate attachment, handoff,
multiple authorized observers, pending input while offline, completion racing attachment,
and crashes between start, attachment and tool-result acknowledgement.
