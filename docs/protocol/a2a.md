# A2A protocol

> **Task design under review.** Message/task behavior below is the target in
> [tasks and conversational A2A](../proposals/a2a-tasks.md). The current endpoint still
> creates task records before handler execution. This docs PR changes no runtime code.

LiveKit endpoints use A2A 1.0 over JSON-RPC 2.0 and HTTP server-sent events.
The [upstream A2A definitions](https://a2a-protocol.org/latest/definitions/)
are the reference for messages, tasks, parts, artifacts, agent cards, and
protocol errors. This page defines LiveKit's endpoint behavior and additions.

LiveKit adds thread addressing, channel and delegation metadata, interruption
and merge information, an optional typed conversation payload, and thread-scoped
authorization. These use A2A metadata and data parts, plus the additional task
request parameters listed below. They do not add task states or part types.

LiveKit fields apply directly to LiveKit endpoints. No `A2A-Extensions` request
or response header, or `capabilities.extensions` card entry, is required.
Clients may ignore unknown metadata and still consume text, progress, artifacts,
and task states. Task lookup requires the additional `contextId` parameter;
clients must supply it as described below.

## The agent card

Every endpoint publishes `<endpoint>/.well-known/agent-card.json`:

| Field            | Value |
| ---------------- | ----- |
| `name`           | the endpoint's name |
| interface        | one, `JSONRPC` (JSON-RPC 2.0 over HTTP, server-sent events for the streams) at `https://<project>.livekit.cloud/agents/<agent>/<deployment>/<endpoint>/v1` |
| `version`        | `a2a_session(version=)`, else the deployment the worker registered under (`LIVEKIT_AGENT_DEPLOYMENT`); a local worker registered under none uses `LIVEKIT_AGENT_VERSION`, else `1.0.0` |
| security schemes | `livekit`, a bearer JWT (a LiveKit project token or a thread grant), always listed and required |
| skills           | one, `delegate`; its description is the endpoint's `description=`, what another agent reads to decide whether to call |
| `capabilities.extensions` | `https://livekit.io/a2a/ext/agents/v1` with `required: false`, always listed by a LiveKit endpoint and optional for others: a capability hint that the endpoint reads LiveKit fields; it grants nothing |

The extension entry may carry `params` declaring the tool a caller's model
sees for the endpoint; `RemoteAgent(url).as_tool()` reads them on first use, unless
`name=` or `description=` given in code override them:

| Param | Type and contract |
| --- | --- |
| `toolName` | string: the tool's name; absent, the card's `name` |
| `inputSchema` | JSON Schema object for the tool's arguments; absent, `{"request": string}` (required), sent as the message's text. With it, the arguments go as the message's first part, a `DataPart` |

A LiveKit endpoint lists the entry without `params`. Spelling and case are
significant; other `params` keys are ignored.

Every endpoint requires a token: a project token or a thread grant.

### Selecting work through a remote tool

The caller's [remote task selection API](../delegation.md#select-work-through-the-same-tool)
adds optional `task_id` to the tool schema. This argument is removed before sending business
input. Known-task selection sets the outgoing A2A message's `taskId` and saved `contextId`;
the model does not supply an input-occurrence ID. A custom card schema keeps its remaining
business arguments in a DataPart and cannot declare the reserved field `task_id`.

A direct Message remains a Message, without a fabricated task. Context reuse, response
recognition and ownership of live task results belong to the caller's conversation, rather
than additional A2A wire fields. Ending local observation leaves remote business work running.

## Threads and messages

The thread is A2A's `contextId`. A first message without one starts a new thread; its
Message or Task response carries the context ID. Subsequent conversation sends it back.
Conversation persistence, authorization and history do not require a task. The platform
resolves phone numbers before dispatch; see [channel routing](../channels.md#channel-routing).
An unknown or unauthorized context is rejected without manufacturing a business task.

Each incoming message carries `messageId`. A request receipt deduplicates delivery
independently of tasks. A retry recovers the same context and saved Message response or
accepted task identity without invoking completed work again. A first-message retry without
`contextId` must recover that same thread on another worker. The receipt is an internal
request identity, not a task. Uncertain external effects still require business idempotency.

Every LiveKit client sends `A2A-Version: 1.0`.

## Messages and tracked work

[A2A allows message-only, task-generating and hybrid agents](https://a2a-protocol.org/latest/topics/life-of-a-task/).
The proposed default is hybrid: ordinary conversation returns Messages; declared work
has a Task. Function tools can execute without creating tasks. A question in plain text is
not an implicit input-required event. The application explicitly declares work through
`@task`, a task-based endpoint, or an explicit task outcome at the transport boundary.

A normal completed `RunResult` or plain application answer becomes a Message if no task
exists. `InputRequired` promotes an exchange once if needed, then suspends that task.
Explicit handler task transitions request task semantics. Inside an ordinary function
tool, values and `Completed(value)` remain tool results rather than transport transitions.
See [handler outcomes](../server.md#handler-outcomes) and the
[lifecycle proposal](../proposals/a2a-tasks.md#messages-and-a2a-exposure).

A direct response uses the standard Message branch, for example:

```json
{"jsonrpc": "2.0", "id": 1, "result": {"message": {"messageId": "msg_reply", "contextId": "AT_x", "role": "ROLE_AGENT", "parts": [{"text": "Hello! How can I help?"}]}}}
```

No task ID or synthetic completed task accompanies this response. Once this exchange
creates or continues a task, its responses follow that task's lifecycle. A separate later
exchange may again return a Message. Remote clients retain that distinction.

## Tasks

A task identifies tracked work, not each incoming message, model turn or function call.
The identity of a declared task execution is also its A2A identity when exposed remotely;
do not wrap it in a second transport task. Progress, input requests and retries keep that
identity. Separate work gets a separate task in the same context.

States are `submitted`, `working`, `input-required`, `auth-required`, `completed`, `failed`,
`canceled` and `rejected`; the last four are terminal. The wire uses upstream enum names
such as `TASK_STATE_SUBMITTED`. Authentication interruption is not customer input.
Timer/external-event waits are execution scheduling facts, not additional A2A states.

| Method (1.0 name, 0.3 name) | Target behavior |
| --- | --- |
| `SendMessage`, `message/send` | a Message reply or a Task for tracked work |
| `SendStreamingMessage`, `message/stream` | a Message response or task events, as described below |
| a message with `taskId` | targets that existing nonterminal task; validate ownership and input correlation |
| `GetTask`, `tasks/get` | an actual task, with `historyLength`; Message-only exchanges have none |
| `ListTasks`, `tasks/list` | tracked work for `contextId`, filtered by status and paged by `pageSize` / `pageToken` |
| `CancelTask`, `tasks/cancel` | explicit cancellation through the execution owner; terminal tasks are not cancelable |
| `SubscribeToTask`, `tasks/resubscribe` | with durable streams, the task as it stands, or its events after a cursor (`-1` for all); then live events until its terminal status or a question; otherwise unsupported |

Task methods currently need LiveKit's additional `contextId` beside `id`. A stock client
that sends only an ID gets `TaskNotFoundError`. This addressing restriction remains separate
from the proposed Message/Task distinction. Closing an observer does not cancel business work.

### Streams and task acknowledgement

A task stream starts with its durable Task record, then zero or more working status updates,
answer artifact chunks and the outcome update. Existing `answer` artifact and metadata
conventions remain. Streamed text is provisional until the outcome: an answer that differs
from it replaces it, under the same `artifactId` with `append: false`. When a later turn's
outcome has no answer (no output, a question or a failure), an empty text replaces what the
turns streamed. A task can finish the current exchange in `input-required` or `working`
without being terminal. Later input or completion events continue the same logical work.

```json
{"jsonrpc": "2.0", "id": 1, "result": {"task": {"id": "AST_1", "contextId": "AT_x", "status": {"state": "TASK_STATE_SUBMITTED"}}}}
{"jsonrpc": "2.0", "id": 1, "result": {"statusUpdate": {"taskId": "AST_1", "contextId": "AT_x", "status": {"state": "TASK_STATE_WORKING", "message": {"messageId": "msg_1", "role": "ROLE_AGENT", "parts": [{"text": "Checking the schedule."}]}}}}}
{"jsonrpc": "2.0", "id": 1, "result": {"artifactUpdate": {"taskId": "AST_1", "contextId": "AT_x", "artifact": {"artifactId": "art_1", "name": "answer", "parts": [{"text": "Tuesday at 10 is free."}]}, "lastChunk": true}}}
{"jsonrpc": "2.0", "id": 1, "result": {"statusUpdate": {"taskId": "AST_1", "contextId": "AT_x", "status": {"state": "TASK_STATE_COMPLETED"}}}}
```

Taskless conversation must not emit task events with absent IDs. Standard A2A has no generic
taskless token-delta/tool-event feed; buffer ordinary Message output or define a negotiated
extension. Promotion must occur before publishing task events, and cannot retroactively alter
an already-returned Message. Client migration and pre-promotion streaming remain review gates.

With durable streams (`LIVEKIT_AGENT_DURABLE_STREAMS=1`), each event of a task is appended to the
task's stream before it is sent, and its SSE `id:` is its cursor. Cloud storage keeps the stream
on agentstore; local storage keeps it in the directory's `streams.sqlite`, which deleting the
thread clears.
`SubscribeToTask` with `id`, `contextId` and `offset` (or `Last-Event-ID`) replays the events
after that cursor, then follows the task until its terminal status, or until it waits on a
question with nothing after it; `offset` `-1` replays from the first event. Without a cursor it
begins, as A2A asks, with the task as it stands, at the cursor of its last event; a task that
ended, or waits on a question, without its stream saying so, has its stored status there. A
terminal task whose stream exists gets its `Task` rather than `UnsupportedOperationError`. A question
leaves the stream open, so after the answer a replay goes on with the answer's turn. A resent
message is answered from its task and adds nothing to the stream, and of two answers to one
question only the first to write keeps its events there; the other's are sent without an `id:`
to its caller. A message to a task that is already working or submitted keeps nothing either:
its own events have no `id:`, and the request that last wrote the task's stream adds the
outcome. So a subscriber reads the outcome, but a `live` follow-up's reply at most as streamed
text that the outcome replaces.
If that request's worker is lost, the stream lacks the outcome: read the answer with
`GetTask`. An answer whose question the stream does not hold within five seconds, even when the
stream does not exist yet, keeps nothing, and the stream is closed there; a question a `live`
follow-up asks beside a running tool is one it may not hold. The caller needs read
on the thread. An event the stream failed to
keep is still sent, without an `id:`, and the stream is closed there, so a reader never resumes
across a gap. A task can also end without its stream closing, when it is canceled, its worker
is lost, or its question closes outside its own turn. In each case a subscription from a cursor ends
with the task's stored status, without an
`id:` (one without a cursor to a task that had already ended, or whose stream is closed, has it in
the `Task` it begins with); a
task that ended while the stream was open is noticed within one long-poll, and ends it after five
more seconds with nothing new, so a turn's last events are not cut off. A caller whose events are kept
and whose response falls behind is sent each event as it makes room, rather than detached at
once as without durable streams; one that stays behind for five seconds in all is detached with
an error, and resumes from its last cursor. A resent message's caller has no cursor and is
detached at once, as without durable streams. An answer another answer beat is paced the same
way, but its events have no cursor either: once detached, it recovers with `GetTask`. An event stream with nothing to send for 15 seconds sends an SSE comment
(`: keep-alive`), so a subscription whose caller left ends even while its task is quiet; a
subscription with nothing to send yet begins with one, once the task, the
stream and the offset are known good, so a refusal is still one JSON body. Without durable streams, events have no cursor: reconnect with
`GetTask` to recover the current state/output, not past chunks. A public tool feed needs its own authorization,
filtering and reconnect contract; the admin journal is not that feed.

## Answering a task

`InputRequired` is an outcome of unfinished work, whether produced natively or mapped from
an imported agent's explicit result. Persist the question and continuation before exposing
`input-required`. If no task exists, create one once; if one exists, retain it. A native
pending tool call keeps its recorded outcome and continuation; a human reply does not
replace that result or call the tool again. A structured application question need not
fabricate a tool invocation. Question wording follows the
[wording contract](../tools.md#wording-and-verbatim).

- A message with the `taskId` of a waiting or working task selects that work, subject to
  validation.
- Without a task ID, conversation routing may recognize and dispatch an answer to its
  original waiting task. Unrelated input stays conversational and leaves the waiting task
  waiting. An answer, once saved for a local question or delivered to a remote task,
  completes a task that then waits on no open question, as
  described below.
- Multiple waiting tasks retain separate input-request identities and destinations.

Under every request policy, a message without `taskId` is new work with its own task, and the
endpoint never picks a waiting task for it: only an explicit `taskId` continues one. What the
conversation then does with the message decides which waiting tasks end: one, several or none.
With a routing model, its result tells which questions the message answers. With
`routing_model=None`, the agent's model sees the open remote questions and forwards the answer
with the remote task's ID, and a waiting child agent takes the message itself. The agent's own
`InputRequired` question then stays open until a message names its task. A tool approval needs a
routing model, in a call too: without one its question is asked again after every answer, and its
task waits until a client cancels it. A handler that saves no conversation has no question to close: its waiting task ends only when a client
names it or cancels it. Batching requests is distinct from merging business-task identities.

Under every policy, a waiting task's question is a copy of the one that its
remote task, child agent or own tool asked: when no original is open any more, the waiting task
completes,
also when the turn that closed the last one then fails or is canceled. On `live`, a task whose tool
still runs goes back to `working` instead, and ends with that tool's turn. `livekit/mergedInto` names
the task that answered it or ended the child agent; an answer given outside the endpoint, as in a
call, or a question that closed without an answer, names none. A question that no message showed closes when the same call
asks again. When a waiting task is canceled, the question of its own tool or child agent takes no
answer any more: the next message that answers it approves nothing, and the agent has to ask again.
A cancel that comes after the answer was saved is refused when that answer completed the task;
otherwise the task is canceled and the approved tool can still run. The question of a remote task stays open,
since the remote agent owns it. Without a routing model nothing records that a message was
an answer, so the task completes without `livekit/mergedInto`. Under every policy, a desk's saved conversation offers a
delegated message only the pending questions of the task it names. On `batch`,
messages share a turn only when they name the same task, or when none names a task; a delegated
message shares none with a direct one.

Native noncompleted `RunResult` outcomes take precedence over application output. A final
completed result becomes an artifact only when an actual task owns it; otherwise it becomes
a Message. Task completion is the execution owner's decision, not an arbitrary nested tool's
return. See [response routing](../text-session.md#responses-to-requests-for-input).

Under the `queue`, `batch` and `live` request policies, a message to a working task is that
task's next turn: the running turn's answer, question, failure or `working` is not the task's
outcome, and both requests end with the next turn's outcome on the one task. Under `live`, a turn that ends
while a tool of the task runs is not the outcome: its reply is a `working` status message. When
that turn answered a follow-up, the reply is also sent on the follow-up's own stream before the
outcome, and a resend gets both. A question or a failure of such a turn is the task's state and not a reply: a follow-up's
request ends with it, unless the task moved on first.

A cancel or a rejection does end the task: a message still waiting for its turn then does not
run, and its request ends with that task. Once a `live` desk has picked the message up, only a
client's cancel ends the task before that message's turn. When the running turn answers the named task under
another one (`livekit/mergedInto`), the message continues that other task, and its request ends,
once that task is answered, on the task it named, which refers there. `reject` accepts no message
while a turn runs; when a named task ends between that check and the message's turn, the message
does not run and its request ends under its own task. A message whose turn comes before the turn
of the task it names takes that task's message along: one turn answers both on that task.

A new message with `taskId` on a terminal task is rejected, while a resend gets the saved result;
create new work in the same context, optionally using `referenceTaskIds`, rather than reopening
it. While a message on `queue` waits for its turn, the server confirms its `submitted` task from
time to time, which moves the status `timestamp`.

## Metadata keys

On the wire, each LiveKit key is the full string
`https://livekit.io/a2a/ext/agents/v1/<name>`. Tables use `livekit/<name>`
as shorthand; that shorthand is not a wire key. The URI is a metadata
namespace, not a requirement to negotiate an A2A extension. Values are JSON;
key spelling and case are significant. Unknown keys have no LiveKit semantics
and must not be interpreted as instructions or authorization.

| Key | Exact location | Writer | Type and meaning |
| --- | --- | --- | --- |
| `livekit/channel` | `Message.metadata` | ingress/client | String channel name; absent means `a2a`. Used to select the endpoint's request policy. |
| `livekit/kind` | `Message.metadata` | delegating caller | String `delegation`: an agent is asking on a person's behalf. Set on every delegated message, never a person's direct message. Overrides channel selection to `delegation`. |
| `livekit/kind` | `Part.metadata` on the conversation data part | delegating caller | String `chat_ctx`; identifies the payload defined below. |
| `livekit/answerContextId` | `Part.metadata` on the conversation data part | delegating caller | Optional ID of the first line sent ahead of older ones, so that an answer comes with its question. Show this line and those after it with the answer, and omit them from the task's saved dialogue: a later message sends them again in order. |
| `livekit/reason` | `CancelTask` request `params.metadata` | client | Free-text cancellation reason; `caller-canceled` when a delegating caller cancels. |
| `livekit/reason` | `Task.metadata` and final `TaskStatusUpdateEvent.metadata` after cancellation | server | String cancellation reason supplied by the client. |
| `livekit/reason` | failed task's `status.message.metadata` | server | String failure code from the errors table below. |
| `livekit/interrupted` | `Task.metadata` and final canceled `TaskStatusUpdateEvent.metadata` | server | Boolean `true` when the handler reports an interrupted result. Absent on ordinary cancellation. |
| `livekit/mergedInto` | `Task.metadata` and final completed `TaskStatusUpdateEvent.metadata` | legacy server records | Previous per-message/batch task correlation; read for compatibility, not a replacement for durable task identity. |
| `livekit/progress` | Working `status.message.metadata`, `Task.metadata` or `TaskStatusUpdateEvent.metadata` | server | Boolean `true` explicitly offers the text for conversational progress. `ctx.update()` sets it. |
| `livekit/verbatim` | `Task.metadata` and final completed or input-required `TaskStatusUpdateEvent.metadata` | server | String prefix of the answer/question to deliver exactly as written; the frontend may phrase the remaining text. |

Server-owned fields cannot be set by a caller to alter task outcomes. An absent
field makes no claim: in particular, `completed` with `mergedInto` means the
answer belongs to the referenced task, rather than an empty successful answer.
For interrupted turns, earlier artifact chunks are partial. A newer request does not
interrupt an active turn; it follows the endpoint’s queue or batch policy.

Working text alone does not request an announcement: a peer can put a draft answer or internal
status there. A remote tool offers only explicitly flagged working text for presentation.
`TaskUpdate.progress` accepts a boolean `true` on the message or its enclosing task/update;
other values do not set it.
Third-party peers can use the namespaced flag without advertising a LiveKit extension.

An example legacy merged-task record, retained for read compatibility:

```json
{
  "statusUpdate": {
    "taskId": "AST_1",
    "contextId": "AT_x",
    "status": { "state": "TASK_STATE_COMPLETED" },
    "metadata": {
      "https://livekit.io/a2a/ext/agents/v1/mergedInto": "AST_2"
    }
  }
}
```

## Tokens

The [authentication contract](../auth.md) owns credential authority, permission
flags, node admission and worker verification. Requests through a LiveKit node
need `agentEndpoint.call` for reach and the appropriate `agentThread` permission
for thread data. `Credentials.thread_grant_token()` includes both grants;
[client examples](../clients.md#tokens) show how to mint them.

These permissions are JWT claims, not A2A metadata. For example:

```json
{
  "agentEndpoint": {"call": true},
  "agentThread": {"scope": "user:42", "create": true, "write": true, "read": true}
}
```

`agentThread.scope` is a string, `threadIds` an array of string IDs, and `all`
a boolean. Permission flags are booleans and default to false; `all` does not
enable missing flags. A subject is required: `scope`, `threadIds` or `all`.
A first message with no `contextId` gets its scope from the authorized claim,
never from the request. See [thread grants](../auth.md#the-thread-grant) for
which subject forms permit creation and listing.

Send the token as `Authorization: Bearer <token>`. An authorization refusal is
an HTTP response outside JSON-RPC; [endpoint authentication](../auth.md#endpoints)
defines its status and error shape. Browser SSE delivery uses a JSON-RPC POST
through `fetch`, with the bearer header.

## Delegation and conversation data

A caller shares its thread with an endpoint only under explicit authority: a
same-project grant token the endpoint verifies as covering that thread, or trust
configured on the caller and verified locally. The destination uses its
own partition and application context. A metadata key, an agent card or its
`capabilities.extensions` entry alone does not establish project membership or
grant access to history.

For an arbitrary A2A server, the first request contains text and `messageId`,
without the caller's thread ID or LiveKit-specific data. Retain the remote
service's returned `contextId` and pending task ID for subsequent replies.
`working` messages provide progress, artifacts provide results, and
`input-required` provides a question. These states work without LiveKit metadata.

### Conversation data part

A delegating caller may attach conversation context as one `DataPart` on the
message, tagged `livekit/kind: chat_ctx`, when the endpoint advertises the LiveKit
extension. Other servers receive the business payload alone.

```json
{
  "metadata": {
    "https://livekit.io/a2a/ext/agents/v1/kind": "chat_ctx"
  },
  "data": {
    "items": [
      {
        "id": "item_1",
        "type": "message",
        "role": "user",
        "content": ["Is my visit covered?"],
        "created_at": 1791322277.4
      },
      {
        "id": "item_2",
        "type": "message",
        "role": "assistant",
        "content": ["Let me check."],
        "created_at": 1791322279.1
      }
    ]
  }
}
```

`data` is the `livekit-agents` chat context JSON: `items`, each with
`id`, `type` (`message`, `function_call`, `function_call_output`), the fields of that type, and `created_at` in seconds.
The endpoint keeps the caller's history separate from its own chat messages
and public task history. An open task can retain bounded dialogue privately
until it ends. The message's text parts are the turn. The remote delegation tool includes
a [bounded caller and frontend transcript](../delegation.md#caller-transcript) by default, even on
a shared thread. The receiving partition may lack recent turns on the caller's
partition. Explicit history supplied to the low-level client still requires a
separate conversation.

The message text comes from the delegating agent, which can be wrong. The transcript
shows who said what: when the agent forwards a caller's answer, that answer is also
the transcript's last line. The caller's lines take precedence. The peer reports the
speakers. The transcript does not verify identity or consent.

The text-only conversation payload has this schema. `items` is required and
ordered; timestamps are Unix seconds. Optional fields may be omitted.

| Item type | Required fields beyond `id`, `type`, `created_at` | Optional fields |
| --- | --- | --- |
| `message` | `role` (`system`, `developer`, `user`, or `assistant`), `content` (array of strings) | `interrupted` (boolean, default false), `extra` (JSON object) |
| `function_call` | `call_id`, `name`, `arguments` (string containing a JSON argument object) | `group_id` (string or null), `extra` (JSON object) |
| `function_call_output` | `call_id`, `output` (string), `is_error` (boolean) | `name` (string), `reply_required` (boolean, default true) |

Only permitted conversation items may be shared. Keep tool calls and their
outputs paired, and exclude the unresolved delegation call. Runtime objects,
private credentials, provider-only payloads, and application context objects are
not part of this payload. A receiver validates the payload before using it as
model history. This contract does not define an audio/image transfer format.

## Additional request fields and attributes

| Field | Location | Type and contract |
| --- | --- | --- |
| `contextId` | `GetTask`, `CancelTask`, `ListTasks`, `SubscribeToTask` JSON-RPC `params` | Required string thread ID, alongside the standard `id`. This is a LiveKit addition to these requests: a stock client that omits it gets `TaskNotFoundError`. |
| `A2A-Version` | HTTP request header | Standard A2A version selection; LiveKit clients send `1.0`. |
| `attributes` | LiveKit threads service, not an A2A message/task field | Application-defined string-to-string map for titles, previews, and flags. Read and updated through the thread API; never grants authorization. |

`contextId`, `taskId`, `messageId`, `referenceTaskIds`, `historyLength`, and
pagination fields retain their A2A meanings except where this page explicitly
adds a requirement. `answer` is LiveKit's artifact naming convention, not a new
artifact field. Thread IDs (`AT_…`) and task IDs (`AST_…`) are opaque strings.

Thread `scope`, expiry, attributes, saved application fields, and TextSession
routing state are stored through LiveKit storage APIs; they are not implicit
A2A metadata. Internal chat-item `extra` fields used for delegation correlation
or approval bookkeeping are not peer-facing A2A protocol fields. Applications
do not need to manufacture them. See [threads](../threads.md) and
[context persistence](../context.md).

## Errors

| Error                       | When |
| --------------------------- | ---- |
| `InvalidParamsError`        | a message with no `messageId`, params that are not an object; a body over the transport's payload budget; `SubscribeToTask` with a malformed `offset` or `Last-Event-ID` |
| `TaskNotFoundError`         | an unknown task id; a `taskId` not in the message's thread; `tasks/*` with no `contextId` |
| `TaskNotCancelableError`    | `tasks/cancel` on a terminal task |
| `UnsupportedOperationError` | a message to a terminal task (`data.taskState` holds its state, below); a message to a thread whose turn runs, on an endpoint whose policy is `reject`; `SubscribeToTask` without durable streams, or for a task that kept no stream (use `GetTask`; for an open task, answered once its stream has not appeared within 5 seconds); `GetExtendedAgentCard` |
| `PushNotificationNotSupportedError` | any push notification config method |
| `VersionNotSupportedError`  | an `A2A-Version` header other than `1.0` |
| `InternalError`             | the endpoint's request budget is exhausted |
| `MethodNotFoundError`, `InvalidRequestError`, `JSONParseError` | a malformed request; a batch request |

The error `data` of `UnsupportedOperationError` is a LiveKit addition that tells its message refusals
apart. `taskState` is the terminal A2A state of the task that the message named, such as
`TASK_STATE_COMPLETED`. `runningTaskId` names the task that keeps a `reject` endpoint busy. A
LiveKit client sends the words of a refused follow-up again, as new work, only when `taskState` is
terminal. Any other refusal, with another `data` or none, is reported and nothing is sent again.

Malformed requests, refused admission and failures before task creation return request/protocol
errors. Do not manufacture a failed task for a Message-only exchange. An actual task can
record a failure with `livekit/reason` on its status message. Existing reason categories are:

| Reason | Meaning under the proposed lifecycle |
| --- | --- |
| `thread-not-found` | unknown context; reject the request when no task exists |
| `worker-lost` | an execution attempt lost its worker; the task owner reconciles saved state before retrying |
| `lease-timeout` | queued request could not acquire its partition within the configured budget |
| `storage-unavailable` | storage did not confirm the operation; reconcile receipts before deciding to execute again |

Do not treat an unconfirmed save as proof of rollback. Reconcile its request receipt,
execution attempt and optional task record. A task can remain working during reconciliation;
a taskless request retains its own receipt and typed uncertainty/error. Retry recovers a saved
Message or existing task rather than allocating new work. `GetTask` applies only when a task
exists. Safe redispatch also requires the task's continuation and external-effect idempotency
contract; blindly resending the initial business request is not a recovery strategy.
