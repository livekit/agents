# The backend API

> **Task design under review.** Message-or-Task reply handling below is proposed in
> [tasks and conversational A2A](proposals/a2a-tasks.md). The current Reply iterator is
> task-oriented; no client/binding changes ship in this docs PR.

Everything a backend does with threads from outside the agent: the
platform's threads service, the tokens it mints, and a client for an
endpoint. The wire underneath is [a2a.md](protocol/a2a.md).

## Threads

A thread (`AT_`) is a record of the platform's threads service, reached
through LiveKit's public API like the rest of agentstore. Its client comes with the storage,
under the project credential:

```python
from livekit.agents.storage import AgentDBStorage, ThreadNotFound

storage = AgentDBStorage()   # LIVEKIT_URL, and the project's key and secret
threads = storage.threads

info = await threads.create_thread(scope=user_id, attributes={"title": "New chat"})
thread_id = info.thread_id
page = await threads.list_threads(user_id, limit=30)                    # one page of the scope
more = await threads.list_threads(user_id, page_token=page.next_page_token, limit=30)
everything = await threads.list_threads()                               # the project's

info = await threads.get_thread(thread_id)                             # raises ThreadNotFound
await threads.update_thread(thread_id, attributes={"title": "Renewal"})   # idle_ttl_seconds=
await threads.delete_thread(thread_id)                                  # its content goes too

await storage.aclose()
```

| Call | Request | Response |
|---|---|---|
| `CreateThread` | optional `scope`, `attributes`, `idle_ttl` | the thread, with its database created |
| `GetThread` | `thread_id` | the thread |
| `ListThreads` | optional `scope`, `page_token`, `limit` (50 by default, 100 at most) | one page of threads, in an unspecified order stable across pages, and the `next_page_token` of the next page, empty at the end |
| `UpdateThread` | `thread_id`, `attributes` (an empty value deletes the entry), `idle_ttl` | the thread; counts as activity |
| `DeleteThread` | `thread_id` | nothing; its content goes with it |
| `GetThreadItems` | `thread_id`, optional `agent`, `after`, `limit` | the history in order, one page: each item's `agent`, `seq`, `message_id` and chat item, and the `after` cursor of the next page |
| `GetThreadTasks` | `thread_id`, optional `status` | A2A task records: `task_id`, optional task label, `status`, `updated_at` |

A thread is a `ThreadInfo`: `thread_id`, `scope`, `attributes`,
`created_at`, `last_active`, `expires_at` (0: never) and `idle_ttl_seconds`; its
database has its id. Times are timestamps and TTLs durations on the wire; the
Python client reads and writes them as seconds. A listed thread carries
`thread_id`, `scope`, `attributes`, `created_at` and `idle_ttl_seconds`, not
`last_active` or `expires_at`: those come from `GetThread`. `list_threads`
returns a `ThreadPage`: `threads`, each a `ThreadSummary` of those fields, and
the `next_page_token`: pass it back as `page_token` to get the next page; an
empty one means the end, and a page may be short while a token is set. The
order is unspecified, stable across pages. `scope=None` lists what the grant
covers: the project's threads under the project credential. A
thread lives in the project's data region and belongs to the project, not
to one agent: any agent of the project continues it.

A thread's `scope` is its subject: an opaque identifier the application
sets for the person or account the thread is about, hashed if it is
personal. It is the one dimension threads are listed by, beside the
project-wide list: paginated, in no particular order, each row
with the attributes the application set, a title or a preview. A thread per
chat with the user as scope is how a sidebar works.

Who lists what follows the grant ([auth](auth.md#listing-threads)): an
`all` grant lists every thread of the project with no `scope`, or one
scope's; a `scope` grant lists its own scope, by default and nothing else;
a `threadIds` grant cannot list.

## A thread handle

A handle addresses a conversation in the platform's threads service, using
the project's key or a thread grant. Sending a message is a call to an agent
endpoint, through `AgentClient`, under the token
[that call carries](#a-client-for-an-endpoint):

```python
from livekit import api
lk = api.LiveKitAPI()

thread = lk.threads.get(thread_id)                                       # a handle; nothing fetched yet
thread = await lk.threads.create(scope=user_id)                          # a new thread for a subject
threads = await lk.threads.list(scope=user_id, limit=30)                 # one page; no activity or expiry

thread.id
info = await thread.info()                                                 # scope, attributes, created, last active
await thread.update(attributes={"title": "Renewal"})
await thread.delete()

items = await thread.chat_history()                       # list[ChatItem]: the thread's history
items = await thread.chat_history(agent="eligibility")    # one agent's partition of the thread
```

`create`, `get`, `list`, `info`, `update`, `delete`, and `chat_history`
use the threads service. Thread history selects configured transport partitions;
it does not flatten private `SessionState` frame histories. See
[thread reads](#reading-a-thread).

An endpoint client owns message delivery, task progress, replies, and
cancellation. A thread ID alone does not choose an endpoint or an agent.
Inside a managed run, `ctx.thread` also exposes scoped partition access.
`TextSession` coordinates execution separately; a thread handle is not a
rehydrated session.

## The boundary

The platform holds what continues a conversation: the id, the history,
state, tasks and journal, the one listing by scope. Your database holds
what your product says about a conversation: which thread belongs to
which lead or order, tags, folders, pins, assignment to a person, unread
counts, search across users, reports. Keyed by the thread id, which is
stable and yours to store. A tagging feature is one table of your own.

## Reading a thread

A thread's history and its tasks come from the threads service's
`GetThreadItems` and `GetThreadTasks`, under the project credential or a
grant with `read`; the agent serves no content routes of its own. The
state, partitions and journal are not readable through these public APIs; only
the [admin API](#admin-reads) reads them. Inside a run,
`ctx.thread` is the durable thread: `info()`, `chat_history(agent=)`,
`update(attributes=)` and `partition(...).tasks(...)`
([threads.md](threads.md)).

## Tokens

`Credentials(api_key, api_secret)` mints and verifies the project's
tokens, from `livekit.agents.a2a`:

```python
from livekit.agents.a2a import AgentThreadGrant, Credentials

credentials = Credentials(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
token = credentials.thread_grant_token(
    AgentThreadGrant(scope=user_id, create=True, write=True, read=True),
    identity=user_id,
    ttl_seconds=3600,
)
```

| Call | Returns |
|---|---|
| `thread_grant_token(grant, identity="", ttl_seconds=3600)` | a thread grant for a browser, a device or a delegating agent; it also carries the endpoint call grant, so a LiveKit node admits it |
| `project_token(identity="worker", ttl_seconds=3600)` | a project credential carrying the `agentEndpoint` call grant, which passes the node to any endpoint of any agent in the project |
| `verify(token)` | the `Principal`: `kind` (`project` or `grant`), `grant`, `identity`, `claims`; raises `Unauthorized` |

`AgentThreadGrant` uses Python names such as `thread_ids`; the
[grant contract](auth.md#the-thread-grant) defines subjects and permission flags.
[Endpoint authentication](auth.md#endpoints) owns authorization errors and
[verification](auth.md#verification) distinguishes client-side token verification
from node admission and worker authorization. Browser integration is shown
[below](#from-the-browser).

## A client for an endpoint

```python
from a2a.types import a2a_pb2 as pb
from livekit.agents.a2a import AgentClient, Message

client = AgentClient(endpoint_url, token=token)
reply = await client.send("Where is my order?", thread_id=thread_id)
# Proposed Reply iteration: Message | TaskUpdate. Task ID may remain None.
async for update in reply:
    if isinstance(update, Message):
        print(update.text)                        # direct answer; no task state
    else:
        print(pb.TaskState.Name(update.state), update.text)
print(reply.task_id, reply.thread_id)              # context learned from either reply kind
await client.send(answer, thread_id=thread_id, task_id=waiting_task_id)   # answer a waiting task
await client.cancel(task_id, thread_id=thread_id, reason="the person requested cancellation")
await client.aclose()
```

`AgentClient(endpoint_url, token=None, conn_options=None)` accepts the shared
[connection policy](models.md#connection-options) and has four calls: `connect`, `send`,
`cancel` and `aclose`. It runs on the framework's Rust A2A client, the one
the server side uses: `connect()`, which `send` and `cancel` call for you,
reads the card once and speaks JSON-RPC over HTTP with server-sent events.
`send(message, thread_id=, task_id=, metadata=, chat_ctx=)` takes a `str` or
a `Message` (`from livekit.agents.a2a import Message`), the typed A2A message
record: `parts` (text, data or file), `metadata` (typed LiveKit keys and an
application map) and an optional `message_id`. With no `thread_id` it
continues the thread of its last reply, and with none it starts a new one.
The request carries the current span as its W3C `traceparent` header, so the
endpoint's turn continues the caller's trace; under `RemoteAgent` that is its
tool call's span.

Every request carries `token` as `Authorization: Bearer`; with no token it
carries none. The endpoint admits a message or a task method only under an
`agentThread` grant covering the thread, and a first message only under one
with `create` and `write` in its scope ([tokens](protocol/a2a.md#tokens)). A
project credential (`agentEndpoint.call` alone) reads the card but is refused
403 for messages, so a backend sends with a thread grant it minted.
`RemoteAgent(url, token=)` sends the token it was given. Given none, for an
endpoint on the project (the origin of `LIVEKIT_URL`, or the project's
`livekit.app` host on Cloud, with `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`
set), each call mints a one-hour thread grant,
identity `delegate`, with `read` and `write` on the caller's thread, and shares
that thread with the endpoint: the message carries it as `contextId`, and the
endpoint answers in it on its own partition
([two brains, one thread](internals/storage.md#two-brains-one-thread)). The
endpoint finds that thread in the project's threads service, so the caller
needs the same storage: a caller without storage, whose thread lives only in
memory, is refused with `thread-not-found`; this does not require a failed task. The same thread grant reads
the card; with no thread to share, a project credential reads it. Off the
project it sends no token.
`chat_ctx` goes as a `chat_ctx` part only to a card that lists the LiveKit
extension ([conversation data](protocol/a2a.md#conversation-data-part)).
The proposed reply iterator yields a direct `Message` or a `TaskUpdate`. A Message keeps its
message/context identity and does not receive a synthetic task status. `Reply.task_id` is
optional until a task is acknowledged; `thread_id` is learned from either kind of response.
Existing task updates retain `state`, `text`, `progress`, `task_id`, `context_id`, `metadata`
and `artifacts`.
A TaskUpdate's `state` is the upstream SDK's protobuf `TaskState`, the same type as `Task.status.state`.
Compare it with constants such as `pb.TASK_STATE_COMPLETED` or `pb.TASK_STATE_INPUT_REQUIRED`.
Authentication interruption is preserved as `pb.TASK_STATE_AUTH_REQUIRED`; it does not mean
the remote task failed or completed. An unspecified observation does not imply an outcome.
The client follows the [A2A task lifecycle](https://a2a-protocol.org/v1.0.0/specification/).

Working text is observable status. `progress=True` means its message or enclosing update
explicitly offers conversational progress; unflagged text does not request an announcement.
The completed update carries the assembled answer. Known LiveKit metadata is projected to
`livekit/<name>` keys in this update; application keys are preserved. Protocol messages and
journal payloads retain the full URI keys described in the [wire contract](protocol/a2a.md).
`artifacts` contains typed `Artifact` records (`artifact_id`, `name`,
`description`, `parts`, `metadata`). `offers_extension` is whether the
card lists the LiveKit extension, a capability hint that grants nothing.

Closing a reply or client ends local observation. Remote business work continues; sending
`cancel()` is an explicit task operation, independent of closing the frontend.

Construct message parts with `TextPart(text=...)`, `DataPart(data=...)` or
`FilePart(url=..., filename=..., media_type=...)` from `livekit.agents.a2a`.
A file part can carry inline `data` instead of a URL when its endpoint accepts
uploads. LiveKit endpoints require an application reference in a URL part;
the application resolves and authorizes that reference. `MessageMetadata` holds
typed LiveKit fields such as `kind`, `channel` and `verbatim`, plus an
`application` map. Application keys are preserved; short `livekit/...` keys in
that map have no framework meaning.

```python
from livekit.agents.a2a import Message, MessageMetadata, TextPart

reply = await client.send(Message(
    parts=[TextPart(text="Where is my order?")],
    message_id="order-question-1",
    metadata=MessageMetadata(application={"order_id": order_id}),
))
```

The returned `Reply` is an async iterator. `await reply.aclose()` releases its
response stream when stopping consumption early. Concurrent pulls raise
`StreamStateError` without disturbing the accepted pull.

A conversation continues with `send` and its thread/context ID. To target existing work,
include its task ID; task correlation does not by itself prove an answer or consent. A retry
with the same `message_id` recovers the same thread and saved Message or accepted task,
including on another worker. Request deduplication does not require a task row.

`tasks/get` and `tasks/list` need the thread's `contextId` beside the standard
params, a LiveKit addition: a stock A2A client that omits it gets
`TaskNotFoundError`. Response events are live only, unless the agent keeps durable
streams; then `tasks/resubscribe` resumes from an event's cursor (see
[A2A](protocol/a2a.md#streams-and-task-acknowledgement)).

## Task and tool activity in the frontend (proposed)

A task card represents unfinished work and its running, input-required or terminal state.
Ordinary function calls can be rendered without a task, correlated by context, run and call
IDs. Do not assume every incoming message or tool call appears in a task listing.

Returning a `TaskHandle` from a managed function tool subscribes its conversation to progress,
input-required and terminal task updates; `.as_tool()` is shorthand for this attachment.
A permitted UI can render them without making the speaking agent announce every event.
The attachment persists across agent handoffs. On reconnect, recover its current snapshot
and pending questions, then observe later updates. Historical progress replay depends on
retention/cursor support; A2A resubscription needs durable streams (see above). A manually started
task can be observed without attaching a conversation. Exact handle subscription method
names/transport remain under review in the [proposal](proposals/a2a-tasks.md#returning-a-handle-attaches-work).

The public A2A stream currently has no general live tool-event feed. The design requires
an authorized, filtered conversation feed or negotiated extension with reconnect semantics.
Do not expose the admin journal or private tool arguments/results by default. A closed
observer does not cancel work; await a terminal outcome or send explicit cancellation.
The [task proposal](proposals/a2a-tasks.md#tool-activity-and-frontend-ui) owns this distinction.

## Admin reads

Administrative tools read a thread's state, partitions and journal through the
AgentDB admin service, `AgentDBService` in livekit/protocol
`livekit_agentdb.proto`, served by LiveKit's public API under
`/v0/projects/p_/databases`: `GetDatabase`, `ListDatabases`, `DumpDatabase` (a
consistent SQLite export of a database, a thread's by its thread id, as a
time-limited download URL), `CreateDatabase` and `DeleteDatabase`; queries go
over the data plane ([connection](internals/storage.md#connection-and-authentication)).
Each call takes a token minted from the project's key and secret for what it touches:
`agentDatabase` `create` or `list`, `read` or `delete` on the database it names, or
`agentThread` `sql` on a thread's ([auth](auth.md#grants)). It runs on a developer's backend and is never exposed to
a customer frontend. Customer frontends use only the threads API and A2A above,
under an authorized grant.

## Calls

```python
dispatch = api.CreateAgentDispatchRequest(agent_name="sales", room=room, thread_id=thread.id)
await lk.agent_dispatch.create_dispatch(dispatch)                              # the job carries the thread
await lk.sip.create_sip_participant(api.CreateSIPParticipantRequest(room_name=room, sip_trunk_id=TRUNK, sip_call_to=lead.phone))
```

The dispatch carries the thread id, and the job hands it to the call's
`VoiceSession`; every way a call gets its thread is in
[threads.md](threads.md#calls).

## From the browser

A chat UI needs no backend of its own beyond the one call that mints a
token ([tokens](#tokens)). The browser uses the
same client with it:

```javascript
const threads = new ThreadsClient({ token });             // scoped: this subject
const chats = await threads.list({ limit: 30 });           // only this subject's
const thread = threads.get(chats[0].id);
const history = await thread.chatHistory();
```

The backend mints the grant; the browser receives only that scoped credential.
To send a message, the client must also be configured with the deployed agent's
endpoint URL and include the chosen thread ID. Use the endpoint-client
[send/reply/cancel contract](#a-client-for-an-endpoint); listing
threads does not implicitly select where a message should execute.

With a grant, `list` takes the subject from the token (the grant's `list`
flag) and `delete` needs the grant's `delete` flag.
