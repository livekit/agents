# Delegation

A frontend agent keeps the conversation responsive while remote agents reason and do business
work. Models, instructions and tools can differ between those roles. The person still speaks
to one conversational partner: the frontend controls wording, pacing and interruptions.

Delegation is communication between agents, rather than a single task. One configured remote
can own several A2A tasks and contexts, ask for input, send progress and return direct messages.
Those observations belong to the conversation's [SessionState](session-state.md).

The [edge cases](#edge-cases) define question routing, corrections, interruption and mixed-channel
behavior. **Unspecified** marks details this contract does not define.

## Declared tasks and direct messages (proposed)

The [task design](proposals/a2a-tasks.md) unifies declared local work and A2A task exposure,
replacing `AsyncToolset` with `@task` / `.as_tool()`. Implementation awaits docs approval.
A task gives unfinished work an owner while the frontend remains conversational. It can
span many tools and input exchanges. Local task tools reuse async-tool execution; remote
communication continues through RemoteAgent. Do not create outer and inner tasks for one
exposed execution.

A remote may return a direct Message or accepted Task. Messages stay messages; a tool call
or question in prose does not automatically supply a task lifecycle. An explicit backend
input outcome suspends its current task and routes the answer back to it. A structured
agent output can provide that signal without an `ask_customer` tool. Preserve native nested
input and approval state before mapping completed application output; see the
[Tau backend design](proposals/a2a-tasks.md#tau-backend-and-imported-agents).

Frontend close detaches observation. Durable execution, wakeups and retention belong to the
work owner; saving a remote reference or returning `Working` does not schedule custom code.

For declared work, returning a `TaskHandle` from a function tool attaches progress, input
requests and terminal outcomes to the conversation. `.as_tool()` uses this same mechanism.
The frontend receives updates without a compulsory model call or announcement for each one.
Handoff preserves attachment; reconnect reconciles saved references and current task state.
Remote task observations follow the same ownership/presentation principles without passing
a Python handle over A2A. See the [handle contract](proposals/a2a-tasks.md#returning-a-handle-attaches-work).

## Configure a frontend

```python
from livekit.agents import Agent, DelegationOptions, RunContext, TextSession, VoiceSession
from livekit.agents.a2a import RemoteAgent

travel = RemoteAgent(
    travel_url,
    id="travel",
    name="travel",
    description="Find and book flights and hotels.",
)
front_desk = Agent(
    name="front_desk",
    instructions="Help travelers. Use travel for searches and bookings.",
    llm=frontend_model,
    tools=[travel.as_tool()],
)
delegation = DelegationOptions(routing_model=routing_model)

async with VoiceSession(
    llm=frontend_model,
    stt=stt_model,
    tts=tts_model,
    delegation=delegation,
    context=store.bind(app),
) as session:
    await session.start(agent=front_desk, room=room)
```

The frontend and router are separate configured models. The framework never substitutes the
frontend model or chooses a provider implicitly. Configure the same owner-level policy for
text and bound direct runs:

```python
result = await front_desk.run(
    "Find a flight to Rome.",
    context=store.bind(app),
    delegation=delegation,
)

text = TextSession(agent=front_desk, delegation=delegation)
result = await text.run("Make that Saturday.", context=store.bind(app))
```

The [persistence guide](persistence.md#session-state-and-explicit-binding) explains loading the
application and declaring its state field. Voice can use the same coordination in memory
without persistence. A durable binding adds recovery across executions.

`RemoteAgent.id` is the stable saved-state and event-eligibility key. It defaults to the
canonical URL; model-facing `name` and `description` are independent. Distinct credential
configurations at one URL use distinct IDs. Reusing an ID with a conflicting live endpoint or
authentication is refused. Saved IDs and addresses do not restore credentials or grant access.

## Conversation flow

```text
+----------+   questions / progress / results   +---------------------+
| Backends | --------------------------------> | Framework state     |
+----------+                                   | Questions + identity|
     ^                                         | required / verbatim |
     |                                         | Answers + delivery  |
     |                                         +---------------------+
     |                                                   |
     |                                       Eligible pending content
     |                                                   v
     |                                         +---------------------+
     |                                         | Frontend            |
     |                                         | Group at presentation|
     |                                         | Low cognitive load  |
     |                                         +---------------------+
     |                                                   |
     |                                            Text / audio
     |                                                   v
     |                                                 Person
     |                                                   |
     |                                     Reply / canonical transcript
     |                                                   |
     |                         +-------------------------+----------+
     |                         |                                    |
     |                         v                                    v
     |               Answer recognition                         Frontend
     |                 (when needed)                     Grounded reply / tool call
     |                         |                                    |
     |                         +----------------+-------------------+
     |                                          v
     |                             +-----------------------------+
     |                             | Delegation admission        |
     |                             | Reuse routing decision, or   |
     |                             | answer intent + one question |
     |                             | -> model-free destination    |
     |                             | Validate, reserve, checkpoint |
     |                             +-----------------------------+
     |                                          |
     +--------- Dispatch to original task ------+
     |
Backend validates answer, continues work, asks a new question or returns a result
```

The frontend may speak while routing runs, but outcome claims require observed outcomes.
Ambiguous routing requires clarification without answer dispatch; unanswered questions stay
pending. Ended tasks cannot receive answers; the frontend explains when an answer could not
be applied.

## A natural conversation

Remote latency does not own the conversational floor. While a tool takes sixty seconds, the
frontend can listen, answer a side question and acknowledge a correction. Stopping playback
must not wait for that remote operation. A backchannel or false interruption follows the
session's [voice policy](voice-session.md); interrupting speech alone does not cancel work.

The frontend should acknowledge admitted work when useful, without claiming that an action
already succeeded. Acknowledgement is model behavior; there is no automatic `announce` option.
If the model spoke before it called the tool, a voice session skips the second acknowledgment.
If it supplied only whitespace or no text, the session asks for a reply. A
`function_tools_executed` handler can change this through `reply_required`. Some realtime
providers always answer tool results. The session keeps that reply on the original speech handle.
Results remain grounded in the remote's actual observations and the application service.

### Moving the conversation forward

The frontend proactively asks the questions needed to advance the person's tasks. Pending
questions live in framework state; the person does not need to request an update to hear them.

The framework reconsiders pending questions after a human turn, a backend question or result,
and whenever the conversational floor becomes available. It supplies eligible questions to the
frontend, which selects and words the next prompt under the [presentation rules](#q1-several-tasks-ask-together).
Eligibility depends on task state, tool access, VoiceTask ownership, passing and follow-up priority.

The frontend handles what the person just said, then asks the next eligible question at a
natural turn boundary. It does not speak over the person. A deferred question is reconsidered
when its blocking condition ends, without another human message. An explicit request to return
later follows the application's deferral policy. Routine progress and repeated acknowledgements
cannot indefinitely postpone eligible questions.

Already-presented questions follow the [passing and reminder rules](#q2-the-person-passes-a-question);
proactivity does not mean asking the same question every turn.

**Example:** A party-size question waits while the person asks about parking. After answering,
the frontend asks "How many people for Friday?" at the next eligible prompt rather than ending
with "Anything else?". If that question was already passed, its reminder follows Q2.

### Pacing and history

Related questions can be grouped when answering them together has low cognitive load. Unanswered
parts remain pending; a question or result cannot silently replace them. A reply can combine
a brief answer or result with a related pending question when cognitive load stays low:
"Friday is confirmed. How many people for Saturday?". Question limits still apply. Exact output
and verbatim material keep their separate delivery and ordering guarantees.

Acknowledgements are optional and use the person's vocabulary. The frontend does not narrate
routing, reservations or message delivery. It explains uncertainty or failure when that affects
the person's request, and claims completion only when supported by the backend's result.

History records what was delivered, including interrupted prefixes. Receiving or generating
text alone is not evidence that the person heard it.

### Responsiveness

No extra model call or debounce is added for grouping. Routing, frontend generation and speech
output still contribute to response latency. Track human-turn completion to first meaningful
text/audio, question arrival to presentation, and floor-wait time separately. For questions
waiting on the floor, also track eligibility to presentation. A filler or progress phrase does
not count as delivering the pending answer or question. Input and interruption remain responsive
throughout routing and generation.

**Unspecified:** numerical budgets for these latency measurements.

## Responding to questions

Text, pipeline voice and realtime voice recognize and reserve responses by the same rules.
Delivery differs: a voice session forwards a matched answer itself, while a text session
sends it with the frontend's tool call. [Select work](#select-work-through-the-same-tool) gives the details.
A tool call waits for the required routing decision, validation and reservation. Speech
claiming delivery or completion waits for the corresponding observed outcome; a tool proposal
alone establishes neither.

Response recognition considers canonical human input, presented unresolved requests and the
person's delivered conversation. It does not inspect another agent's private model history
or assume that every new message answers the latest question.

The router may select one or several requests, identify a correction to a held response, find
no match, or request clarification. The native owner validates that decision against the
exact offered occurrences and current human words, then checkpoints the reservation before
allowing dispatch. An unavailable or ambiguous detector keeps requests pending and lets the
frontend clarify; it does not guess a destination.

Recognition and dispatch eligibility are separate. If a local child is current without the
relevant remote tool, a recognizable response to an earlier question is retained. It can be
forwarded when an eligible agent returns. Changing the speaking agent does not redirect it.
`VoiceTask` input stays with its own temporary interaction and does not automatically answer
an earlier remote question.

A correction can replace a held remote response until the session prepares its outgoing
message. Preparation fixes the answer and removes the question from response recognition.
A later correction can reach the same task as a follow-up. If delivery is uncertain, the
framework reconciles the original send. Recognition itself never grants business approval.

### Answer routing and backend validation

The routing model identifies which questions a reply addresses. The framework validates the
selection and tracks reservation and delivery. Each backend decides whether the information
is sufficient or valid for its work.

Acknowledgements reflect the observed state: recognizing an answer does not mean it reached
the backend, and delivering it does not mean the business task completed. If the task ended
before the answer could be applied, the frontend explains that instead of saying "Done".

A backend needing more information asks a new follow-up or clarification question on the same
task. The frontend presents it under the pacing rules; it does not independently reject the
answer or repeat the original question while awaiting backend validation. Other unanswered
questions remain pending.

**Example:** "Six for Friday" answers Friday's party-size question only. Friday's backend can
then ask "Only tables for four are available; would four work?". That is a new question on
Friday's task. Saturday's party-size question remains pending.

### Question requirements

The backend declares whether an answer is required for its work through the question's
`required` attribute, independently of `verbatim`:

```python
InputRequired("How many people?", required=True, verbatim=False)
```

`required=True` means the backend cannot proceed with that work without an answer.
`required=False` permits proceeding without the information under the backend's policy; it
does not automatically resume the task or manufacture an answer.

The attribute travels with the question through local delegation or A2A metadata, persists
on its pending-question record, and is included in the frontend's presentation context.
Grouping and rewording preserve each question's requirement. The frontend uses this information
with the application's reminder and refusal policy; the attribute does not mandate a reminder
frequency, timeout, pause or cancellation.

**Unspecified:** the default value, the A2A metadata key and handling of peers that omit it.

## Select work through the same tool

The remote tool has an optional `task_id` argument:

```json
{"request": "Why do you need the date?", "task_id": "booking-42"}
```

The task must be known on that configured remote. An open task supplies its saved `contextId`. The
ID of an ended task starts new work in the same conversation, without asking a routing model, also
when another task is open. Words recognized as the answer to the ended task's own question are the
exception: they are not a request of their own, and the call reads that the task has ended.
Selecting a task can clarify or correct work. It cannot by itself answer the
task's question. Input-occurrence IDs remain framework correlation and do not appear in the
model's arguments.

With `task_id` omitted or null, the owner routes the proposed tool call separately from human
response recognition. It can forward a captured response, continue known work, start new work
or, for a call that running work already covers, send nothing. One human turn can answer a
flight question and start an independent hotel search.

When a voice session automatically forwards an answer to a live task, the task
gets the caller's entire message, including any additional request. For this
reply a pipeline frontend tells the model that forwarding is underway. The
remote's delegation tool stays in the list, and the session acknowledges a call
to it without sending it again. Realtime providers can propose such a call before
routing finishes. Other remotes remain available. The restriction expires on the
next turn. Text sessions still route each proposed call.

A final transcript that corrects the answer before it is sent changes the words the task gets.

If the session cannot deliver the answer, the model gets it back as a failed call of that
remote's tool, with the caller's words and the `task_id`, and tells the caller. The task still
waits for an answer, and its own call stays open. A task that ended first reports its own outcome
instead. The session never sends the answer again by itself.

`DelegationOptions(routing_model=None)` explicitly disables automatic routing. An explicit
`task_id` then continues open work. Omitting it starts new work, and so does the ID of a task that
the backend merged into one that still runs. Unknown and foreign IDs return tool feedback before
dispatch. A card schema cannot declare a business field named
`task_id`; the framework strips that reserved argument before sending business data.

New work reuses that remote's saved default A2A context for this conversation, without
inheriting a task ID. A response or clarification keeps the selected task's own context.
Configure distinct stable remote IDs when the application needs independent remote
conversations; each ID retains its own default context.

When a follow-up names a task already known to have finished, the framework starts
new work with the original request and no task ID. If the peer rejects a continuation
and its error names a terminal [`taskState`](protocol/a2a.md#errors), the framework makes
one fresh request. This applies whether the tool supplied the ID or the router selected the
task. A reserved answer, cancellation, uncertain delivery or any other refusal cannot trigger
this fallback.

### Caller transcript

By default, `RemoteAgent` sends recent caller and frontend dialogue to peers that
advertise the LiveKit extension. Set `RemoteAgent(target, share_transcript=False)`
to disable this per remote.
Other A2A peers receive the usual business payload.

- New work gets the last five caller turns with the frontend's replies. Each text
  input counts as a turn, even if the frontend stays silent. Consecutive speech
  recognition fragments count as one voice turn.
- Follow-ups send the task's unsent dialogue in order, oldest first. Each
  acknowledged version is tracked by message ID, text and frontend interruption
  status. Revised lines go again. If a send fails or the window fills, the remaining
  lines stay eligible for the next follow-up while they remain in session history.
- A matched answer stays the exact message text. It is also the last line of the
  transcript, where the backend reads that the caller said it. The answer and the
  frontend question it answers take priority if they fit as a whole. If a full window
  puts them ahead of older dialogue, the backend shows them with this answer only,
  and the next follow-up sends them again after the deferred lines.
  The framework excludes questions presented only for other tasks and answers
  reserved for them.
- Each send includes at most 16 messages and 4,096 characters across both
  speakers. The framework never truncates a line. A frontend reply longer than
  the entire limit separates speech turns but uses no space. The framework excludes
  instructions, tool calls, tool results and media. Dialogue can still include unrelated details.
  Disable sharing for peers that should receive only the request or answer.

The [conversation data part](protocol/a2a.md#conversation-data-part) is available as
`ctx.caller_history` for the last message in the batch. When the handler runs
`ctx.message` with its bound session, the model sees a separate user message
before each request. It labels transcript lines as `caller` or `frontend`, marks a
frontend line that the caller cut off, and tells the model to give the caller's words
priority over the frontend's interpretation.
Only the caller's own lines about the action can supply approval or set limits.
The backend still decides whether the caller approved the action and asks for
clarification if needed.

Incoming lines take priority over older context. If a peer
exceeds the limit, a discarded correction removes only the old version of that
line. Unrelated lines remain eligible within the same limits.
An open task keeps the most recent lines privately under the same limits. Closing
the task clears that copy. Stored chat messages and public task history omit the
transcript.

In later turns the model sees each delegated message as a request from the frontend,
which cannot supply approval, even if it repeats the caller's words.
The text that handlers and tools receive stays unchanged. If the backend delegates
again, it excludes delegated messages from the dialogue it shares.

### Single-question fast path

When a tool call is established as answering a question and the called remote has exactly one
eligible pending question, the framework selects that destination without routing inference.
The count is scoped to that remote's identity, not all backends or all tasks in the conversation.
The question must be presented, unresolved and attached to a nonterminal task the caller can
access. Native validation, reservation and checkpointing still apply before dispatch.

Answer intent must be established independently of the question count. Calling a remote tool,
or supplying a `task_id`, does not by itself mean answering its question: the call can clarify
existing work or start unrelated work. If intent or destination requires interpretation, the
configured router is used; any existing valid routing decision is reused rather than repeated.
Model-free selection does not validate the answer's business content or grant approval.

**Example:** The restaurant tool has one eligible question, "How many people?". A call known
to forward "Six people" uses that question without another routing-model call. "Does it have
parking?" does not consume the question merely because it is the only one. Questions waiting
on the taxi tool do not affect the restaurant tool's fast path.

### Targeting a remote task

The model targets work by the peer's raw A2A task ID, never an invented handle. The ID appears
wherever the model may refer back to the task, with a one-line description (the original
request) so "the export" maps to an ID:

| Where | What the model reads |
| --- | --- |
| A voice call's output while the task runs | `Remote task <id> is running ("<request>"). ... pass task_id "<id>"; never say the ID to the person.` |
| The same output when the call's `task_id` names an ended task | `Remote task <id> is running as new work, because task "<named id>" has ended ("<request>"). ...` |
| Before the peer assigned an ID | The request was sent, but has no task ID yet, so it cannot be continued or cancelled by ID. |
| A realtime call's output while its task waits for an answer | The same question output a text run records |
| A text run's question output | `waiting for the person's answer to: <question>`, then `Asked by remote task <id>: ... pass task_id "<id>"` |
| Questions asked in a call | Each question's JSON carries its `task_id`; the prompt says IDs are never spoken |
| The end of each pipeline voice request while a task is open | The task's request and status, its open question, and its `task_id` once it has asked one; see below |
| The end of a pipeline voice request after the last task ended | That task's request, the last update it took if its result is on a later call, status (`ended` or `failed`) and result; see below |
| The remote tool's `task_id` and `cancel_<tool name>`'s `task_id` | Described as the ID exactly as the remote tool's results gave it |

IDs are for tool calls only. Presentation prompts that carry them tell the model never to say
them; verbatim questions, exact output and spoken results never include them. A finished
task's result replaces its running fact when it arrives, not when it is spoken: ended work
cannot be continued or cancelled. On a call, the result or failure of a task that took later
messages is the output of the newest call that sent one, so it does not read as the answer to an
older request:

| The call | What the model reads once the task ended |
| --- | --- |
| The newest one whose message the task took | The result or the failure; empty after a cancel or an end with no result |
| The task's first call, when a later one carries the outcome | `The request ("<request>") has ended; its outcome, if any, is a later item.` |
| One between them | Still `Follow-up forwarded to the existing task.` |

Until the task ends, its first call keeps the running fact or the open question. The outcome is
written when the steps that made the first and the newest call are recorded, so a slow local tool
in either step holds it back. If one of them never is, as when the session closes first, the other
call takes the outcome. An answer that a voice session forwards by itself has no call, so the
outcome stays on the newest call before it.

If a message may have left but its reply is lost, and the task does not show the message yet, its
call reads that the message is not confirmed. A message that never left, as when the connection is
refused, is an error and can be sent again. When the task ends, a voice session reads it once, for
at most 1.5 seconds. If the task's history has the message, its call gets the outcome. If the
history does not have it, or the read fails or takes longer, the outcome stays on the earlier call
and the message stays not confirmed: a peer may leave messages out of its history, so this does not
prove that the task ignored it. The model is told to offer to send the message if the result does
not show it.

When a desk attaches a message that names no task to a running task, an outcome that arrives at the
same moment can stay on the earlier call. When a message names a task that was merged into another,
the outcome is the output of the other task's newest call, which can be older than that message. The
application's `ToolCallEnded` still names the first call, whose body is what ended, and comes when
the task ends, also while the history waits to write the outcome on the newest one.

A pipeline voice call never rewrites the call's output while the task runs. The current status
of each open task goes in the last message of the request instead, and is not saved in the
history. The start of the request then stays the same from one turn to the next, so a
provider's prompt cache keeps its hits. For the same reason, a tool whose message the session
already forwarded stays in the tool list; a call to it is acknowledged and not sent again. A
realtime model reads its own copy of the history, so its calls' outputs still carry the open
question.

The status shows only what the reply's context shows, so text that an application hides from a
reply stays hidden. Each open task has a `can_send` flag. When the reply asks a task's question,
the question carries the flag and the task is omitted from the status list. The flag is true
when the model can still send relevant details from the person's message to that remote task.
Local tasks, unavailable tools and messages already handled by session routing get `false`.
Once a call targets a task, only that task's flag changes, even if another task uses the same
tool. The next reply starts with a fresh decision for the new message.

While no task has the person's last words and one can still take them, the request ends with
that fact. It asks for a short sentence that tells the person to wait, and a call with those
words, in one reply: a call without words leaves the person in silence. A question that arrives
while the person speaks is asked in the reply to them. That request ends the same way, so words
that give something new are sent first.

When no delegation is open, the status repeats the result of the task that ended last if the
model can call its tool in the reply to the person. When the result is the output of a later
call, that call's request is shown as `last_update` beside the task's first request, so the
result does not read as the answer to the first one. The original output can be far back in the
history. The status says only that this task ended and did not receive the person's later words.
An unrelated function tool can still be running. While any delegation is open, even one omitted
from the status because the reply asks its question, no ended task is shown. A verbatim result
is shown only once the session has started to say it.

Beside the remote tool, `.as_tool()` offers a sibling `cancel_<tool name>` tool for the person's
"stop that" requests:

```json
{"task_id": "booking-42"}
```

Its schema is the framework's, never the card's: it takes only the `task_id`, so the model never
invents business input to stop work and no business data travels with the control. The task
must be known on that configured remote and nonterminal; unknown, foreign and ended IDs return
tool feedback before any control is sent. It runs through the same native control as
`tasks[task_id].cancel()`, below, in voice, TextSession and a bound Agent.run alike. Its output is
a plain fact for the frontend to relay:

| Observed | The model reads |
| --- | --- |
| The task's state is canceled | The task is cancelled; it has stopped. |
| The peer definitely refused the control | That task could not be cancelled. |
| A lost reply, or reconciliation showing work still running | Cancelling the task was requested, but it is not confirmed yet whether it stopped. |

One live task has one native observer, which brings its one result. Further calls to it wait
for message admission. A peer merging requests cannot create another observer or result.
Native state, rather than copied model-history metadata, owns continuation authority.

## Progress and exact output

```python
@booking.tool
async def reserve(ctx: RunContext[App], itinerary: str) -> str:
    await ctx.update("Checking availability.")
    reservation = await ctx.context.bookings.reserve_once(itinerary)
    outcome = await ctx.say(f"Your booking reference is {reservation.reference}.")
    if outcome != "delivered":
        return "The reservation was confirmed, but its reference was not heard."
    return "The reservation was confirmed."
```

Both methods enqueue immediately and return a private awaitable: `ctx.update()` an
`Awaitable[None]`, `ctx.say()` an `Awaitable[SayOutcome]`. Omitting an await allows the body
to continue while admitted work remains owned and ordered. Canceling or discarding that
waiter does not cancel admitted delivery.

| Operation | Await guarantee |
| --- | --- |
| `ctx.update(text)` | Progress was admitted; the frontend may word or batch it later |
| `ctx.update(text, silent=True)` | Status was admitted without requesting conversational wording |
| `ctx.say(text)` in voice | The exact text completed the configured local output boundary: audio playout when audio is attached, or text delivery in a text-only session |
| `ctx.say(text)` in text/A2A | The exact text reached that execution's live output boundary; with durable streams, it was kept in the task's stream while its caller was still reading, so a caller detached since gets it when it resumes |

Awaiting `ctx.say()` returns how the exact text ended at that boundary, like a speech
handle's interrupted state, and never raises for undelivered output:

| `SayOutcome` | Meaning |
| --- | --- |
| `"delivered"` | The complete words reached the boundary and are recorded once |
| `"interrupted"` | Stopped first: an interruption, or the session, stream or turn closed |
| `"failed"` | The output failed or its owner was lost, or no live output can carry it |

The waiter settles promptly with any outcome; it never cancels business work or undoes an
external effect. Interrupted exact output is not automatically replayed or recorded as fully
delivered. An A2A backend's `await ctx.say()` does not acknowledge downstream speech. Each hop reports its own boundary;
stock A2A provides no end-to-end “heard by the person” receipt, and a busy remote never
delays stopping its words on the call. A plain result-only run has no live output and reads
`"failed"` instead of recording invented human history. Only a refusal before admission,
such as a tool with no live invocation or text over the payload limit, raises.

A realtime voice session needs an explicit TTS provider or TTS node for exact tool speech.
Without that path, exact delivery is refused before audio generation.

Exact output remains ordered through final body return and nested delegation. It cannot be
coalesced away like ordinary progress. Receipts remain private; applications need no receipt
class or additional controller. External business APIs still need their own idempotency and
reconciliation, as represented by `reserve_once` above.

## Long work on a backend

An endpoint can opt into `inbox="live"`. Run its managed conversation through the
store binding. Identified tools can release the foreground while their bodies continue; one
native owner serializes subsequent model turns and result delivery.

An unaddressed message is handled by the current local agent and retains its own transport
task. An explicit `taskId` continues that task. Results, checkpoints and exact output retain
their original source even when another handler is current. Queue and batch admission follow
the configured endpoint policy. The
[server guide](server.md#a-message-while-a-turn-is-running) owns admission and policy options.

Closing a response observer detaches it from business execution. It does not cancel the task.
The endpoint owns held bodies, their cleanup and final commits until those settle or explicit
cancellation is admitted.

Cancellation follows task ownership rather than the local agent tree. If task B is already
continuing a child that task A started, canceling A leaves B and that child's current work
running. Sharing a child context does not give A cancellation authority over B.

## Result content and interoperability

Remote agents can return SDK Messages, Tasks and streaming status/artifact events. A direct
Message stays a message; it does not create a synthetic task. Task history and optional
metadata/artifacts may be absent. Inspection preserves SDK records, parts, artifact ordering,
metadata and extensions independently of frontend presentation.

For the model, text-only results remain text and a sole data part keeps its JSON value.
Mixed data and files retain their SDK structure. A named `answer` artifact does not discard
other final data/file artifacts. URL files are represented without fetching them. Inline
bytes stay in the SDK observation; the model receives filename, media type, byte count and
their retained location, without claiming to have read their contents.

Ordinary model material is bounded. An oversized completed result produces a neutral fact
that the result is retained, rather than truncated JSON or an error inviting the model to
repeat completed business work. Required exact text keeps its independent delivery promise.

Unflagged working text remains status. A namespaced progress flag offers it for conversational
presentation; explicit exact text follows the ordered output path. Authentication-required
status is not a human input question. Unsupported private protocols fail explicitly rather
than being guessed from wording. [A2A](protocol/a2a.md) owns wire shapes and metadata keys.

## Cancellation, uncertainty and recovery

```python
remote = app.session.remote_agents["travel"]
await remote.tasks[task_id].cancel()
```

Cancel through a bound task view, or let the model use the remote's `cancel_<tool name>`
tool. Its native owner journals intent and dispatch progress;
success requires persisted observation of remote cancellation. A lost reply is not proof that
the task stopped. Concurrent callers, the model's tool and the application alike, share the
pending attempt; after definite refusal, a later explicit call may issue another request.
Ending a call never requests cancellation.
[Persistence](persistence.md#canceling-retained-remote-work) owns binding and current-credential
requirements for controls between runs.

Recovery restores committed task/context/input references and reconciles their current state.
An accepted terminal observation cannot be reopened by a late working poll. Only proved final
content and the accepted terminal event's own presentation policy become a recovered result.
Cached partial artifacts from a broken stream do not become a fabricated complete answer.

Preparing a request persists its immutable content before dispatch starts. After an uncertain
send, retain that identity and reconcile with a known task or supported peer evidence. Missing
task identity or unprovable admission remains unknown; do not resend business work to restore
observation. Python stacks and transient speech queues are not recovered, and uncertain speech
is not blindly replayed.

Stock A2A task lookup/resubscription can recover supported current observations without
guaranteeing every missed update. Durable cursor replay is a separate capability. Request IDs,
local journal sequence and inherited SSE event IDs do not by themselves establish replay or
deduplication guarantees.

## Edge cases

### Tasks and questions

A **task** is a piece of backend work, such as booking a table. Each question has its own
identity and task destination, even if its wording matches another question. Replayed updates
do not create new questions; a backend asking for clarification does.

A reply can answer one question or several. For Friday's and Saturday's dinner bookings,
"Six for Friday" answers one party-size question and "Six for both" answers both. If the
person says only "Six" and either dinner is plausible, the frontend asks which one.

### Questions from backends

#### Q1. Several tasks ask together

At presentation time, the framework offers eligible pending questions. The frontend starts
with the next question in arrival order, subject to passing and follow-up priority. It can
merge a related question, including from another task or backend, when answering together has
**low cognitive load**: no topic switching, unrelated details to remember or unclear destinations.
Unrelated questions wait. In voice, at most two underlying questions are asked before the
person's next turn; verbatim questions are asked alone.

Grouping uses the normal frontend presentation generation, with no background grouping,
debounce or separate model round trip. Questions arriving while the floor is occupied can
be grouped at the next opportunity. Those arriving after selection wait for a later prompt,
including during streamed text. Answered or withdrawn questions are excluded; if a selected
question becomes ineligible before delivery, it is withdrawn.

The [routing model identifies the answered questions](#answer-routing-and-backend-validation);
the framework retains unanswered ones. The frontend follows up on missing or ambiguous parts
under the passing and pacing rules. Grouping never makes a partial answer resolve the whole group.

Grouping follows the [responsiveness requirements](#responsiveness); it does not add a wait
for another question to arrive.

**Example:** "How many people for Friday's dinner and for Saturday's?" can collect both
answers. "Six Friday, four Saturday" answers both; "Six for Friday" leaves Saturday pending.
"Six" requires clarification about which dinner or whether the person means both.

#### Q2. The person passes a question

A side question does not answer or close a pending question. Other waiting questions can
proceed, and the person can answer the passed question later.

The application defines whether and when the frontend revisits a passed question, how many
reminders are appropriate, and how to handle an explicit refusal. The framework retains the
question and its destination and applies that policy at presentation time. It does not impose
a fixed reminder limit or require the frontend to offer pausing or cancellation.

A brief diversion and an explicit deferral are different: after a side question, the frontend
can return to pending work; after "Let's leave that until later", it respects that request under
the application's policy instead of immediately asking again. Required questions remain pending
but do not override an explicit deferral.

The backend communicates its need for an answer through the
[question's `required` attribute](#question-requirements). Passing a question does not itself
cancel the task, start a timeout or supply consent.
A clear refusal is a response the backend can handle; the resulting business behavior belongs
to the application.

**Example:** After "How many people for Friday?", the person asks about parking. Friday's
question stays open. One application can ask it again after answering about parking; another
can move to Saturday's question and return to Friday later. "Six for Friday" still reaches
the original task. Neither policy automatically cancels Friday's booking.

#### Q3. Which question receives an answer?

Recognition considers presented, unresolved questions. Clear replies select one or several
questions; partial replies leave the others pending. Ambiguity causes clarification without
dispatch. The framework forwards the person's actual words to each selected destination.
Recognition does not grant business approval.

A bare "yes" or "no" applies only to a presented question with a clear destination.
Information supplied before presentation follows the [confirmation rule](#q4-the-answer-arrives-before-the-question-is-shown).
An unheard read-back cannot be approved by a bare confirmation.

**Example:** With Friday's and Saturday's party-size questions open, "Six" requires "For
Friday or Saturday?"; "Six for both" answers both. A bare "yes" to Friday's heard read-back
does not confirm Saturday's unheard one.

#### Q4. The answer arrives before the question is shown

Information supplied before a question arrives or is presented remains part of the person's
request. When a pending question asks for that information, the frontend offers the known
value for confirmation instead of asking from scratch or silently resolving the question.
This applies to information from the initial request as well as later input.

Confirm an unchanged detail once within its request's scope. If the backend asks for that
same detail again, reuse the confirmed information without another confirmation turn. Changed
values, conflicting information or a different request can require confirmation again. Reusing
a fact does not reuse an old question reservation or approve a separate business operation.

Confirmation stays tied to the question, task and human-supplied value. A correction supplies
the revised value to that task; ambiguous confirmation requires clarification.

**Example:** "Book a table Friday" is followed by "For six" before "How many people?" is
heard. The frontend asks "Six people for Friday, right?". "Yes" confirms six for Friday;
"Actually seven" supplies seven instead. Repeating Friday's party-size question does not
require another confirmation of the unchanged value. Saturday remains unaffected.

#### Q5. The answered task asks a follow-up

In voice, an answered task's follow-up can lead the next prompt if it is ready when that
prompt is selected. Priority lasts at most three seconds after answer delivery and ends when
the person speaks or the backend reports progress or a final outcome. A follow-up received in
that window can take priority once per answer, never twice consecutively. Related questions may
still be grouped under Q1.

The window does not reserve silence: another eligible question can proceed immediately. A late
follow-up joins the pending questions without interrupting an already selected prompt.

**Example:** After "Six for Friday", "Inside or outside?" arrives before the next prompt is
selected and can lead it. If only Saturday's party-size question is ready, the frontend asks
that instead of waiting for Friday.

#### Q6. A question no longer applies

When a task is canceled, fails or completes, its unanswered questions are withdrawn. Queued
questions from that task are not presented, and the next eligible question can proceed.
A late question or answer cannot reopen ended work.

If the person answers a withdrawn question, the frontend explicitly explains why the answer
cannot be applied. It does not acknowledge success or silently start replacement work. If a
grouped answer reaches one task but another was canceled, the frontend distinguishes those
outcomes. Any offer to start new work follows the application's policy.
User-facing wording names the person's request or activity, not internal tasks or task IDs.

A cancellation request with an uncertain outcome is not an observed cancellation; the
frontend reports that uncertainty rather than claiming the task has stopped.

**Example:** Both dinner tasks asked for a party size, but Saturday's task was canceled before
"Six Friday, four Saturday" arrived. If Friday is still being arranged with the delivered
answer, the frontend says "Friday is still being arranged for six. Saturday's booking request
was canceled, so I couldn't change it to four." It does not say both bookings are done.

#### Q7. A question is interrupted

A question counts as presented when the reply that was told to ask it is heard to its end. The
session does not compare the words with the question, so any phrasing or language works. The
routing model reads those words together with the person's answer. Words before a tool call do
not count: the reply after the tool call is told to ask again. If a reply is cut off or says
nothing, none of its questions counts as presented, and they stay pending. In text, the same
rule uses content actually delivered to the person, not generated tokens.

After handling the interruption, the frontend is told to ask the questions that are still open
at the next eligible opportunity, and to use what the person already heard to avoid repetition.
A question already answered is not asked again. Verbatim questions retain their exact-wording
guarantee. Reminder and deferral policy still apply.

**Example:** "How many people for Friday? And for Saturday?" is interrupted after the first
question, and the person says "Six for Friday". Neither question counts as presented. The
frontend passes the answer to Friday's task through the remote tool. Saturday stays pending;
the frontend can ask "And for Saturday?" without repeating Friday. If only "How many..." was
heard, the frontend asks both again.

### Changing a request

The person can change dates, correct an answer or revise one of several requests while the
backend is working. These rules explain which request receives the change and what happens
to information already sent.

#### C1. The person changes or repeats a running request

The frontend identifies affected work and preserves unchanged constraints. An earlier result
cannot satisfy a revised request. Repetition alone does not authorize another business action.
An explicit `task_id` continues known work; continuation does not undo committed effects.

With a routing model, a change, a correction or an added detail continues the running task:
the backend receives it as one more message. On a `queue` backend the running turn ends first,
its effects kept, and only the outcome of the turn with the change is sent. On every backend the
model is told in that turn's request, never in its history, which question, answer or failure its
caller did not get, until the task sends an outcome. Such a question is closed as `superseded`, so
the change does not answer it. A handler that calls its own model gets no such note. A repeat, or a
question about how the work is going, sends nothing while a running call brings the task's
result, or its question that the person has not heard yet; otherwise the call is sent. A call judged
a repeat of submitted, working or ended work is never new work, because it could act twice. A call
that names a task already known to have ended is not judged: it is new work, even when it repeats.
Nor is a call judged to answer the task new work. A repeat of a task whose question the person has
heard goes to that task like a change. A call judged to continue an ended task is new work, so a
repeat sent as a change can still act twice when its task has ended. A call that names an open task
is a message to that task, also when it is judged to be new work. Routing never cancels or
replaces a task. The call reads:

| The call | What the model reads |
| --- | --- |
| Its message went to an existing task | `Follow-up forwarded to the existing task.` |
| It sent nothing, because an open or just-ended task already covers it | `This request is already tracked by the existing remote task; ...` |
| It repeats work that ended at the backend unseen | The outcome of that work, or the outcome or question of the task it was merged into |
| Its task, or the one it was merged into, still works, and the backend refuses the subscription to it | `The remote agent is still working on this, but its result will not arrive by itself. ...` |
| The backend refused its message because the task had ended there, even if the frontend had not seen that | The same as for any new work; the task is saved as ended |
| It passed on the answer to a question of a task that has ended | `the task has ended; start new work without task_id` |

A message becomes new work only when it never left the ended task's queue, or when the backend
refused it with `UnsupportedOperationError` and a terminal `taskState` in the error data. It then
goes out once more, with the recent transcript that new work gets. This is also so when the backend
answered the ended task under another open one: the session never sends the message there itself. If
the backend refuses the new work too, or after a lost reply or any other error, it is not sent
again, and the model reads the error.

**Example:** "Find a table Friday for six" becomes "Make it Saturday". Six remains the party
size, and a Friday result cannot be presented as Saturday's booking. The same task receives
"Make it Saturday".

#### C2. A change answers an open question

A reply to an open question continues its task, even if it changes the offered choices.
The backend validates the reply and can revise its work or ask for clarification.

**Example:** "Friday at 7 or 9?" receives "Actually Saturday". The same booking task receives
those words and can search Saturday or ask which time.

#### C3. The person corrects an answer

A held answer can change until local delivery or remote send preparation. A prepared
send keeps its identity even if a routing decision started earlier and finished before
dispatch. Corrections do not undo committed effects. After dispatch, a correction continues the
task as in C1.

**Example** — The person says "Six" and then "Sorry, seven". If the session still holds
the answer, it sends only seven. If it already prepared the message for six, that send
proceeds and the frontend can send seven as a follow-up to the same task.

#### C4. Several tasks are running when a change arrives

Only identified tasks receive the change; unrelated work continues unchanged. An ambiguous
destination requires clarification. This also applies to tasks on one backend. Each change
continues its task as in C1.

**Example:** "Seven people for Friday" changes Friday only; "Seven for both" changes both
dinner bookings. "Seven" requires clarification if either booking is plausible.

### Results and interruption

#### R1. A result arrives during a human turn

In voice, results do not take the floor while the person is speaking, or while the reply to
their turn still runs a tool. A result is in the conversation once it arrives: the frontend
includes it in a relevant reply or presents it afterward, and does not describe that work as
still pending. A realtime server that only takes new items is the exception: it learns the
result with the reply that presents it, and if the person asks first, it answers from the output
that the call first had.

In text, the reply accounts for available results. A result that misses the reply's inclusion
boundary remains pending for later presentation.

**Unspecified:** the inclusion boundary when a result arrives after reply generation begins
but before output is delivered, including whether the prepared reply is revised.

**Example:** While the person asks "Does the restaurant have parking?", Friday's table
is confirmed. The frontend lets the person finish, answers about parking and reports the
confirmation in that reply or afterward. It does not say the booking is still being checked.

#### R2. Two results arrive close together

Results ready at the same presentation opportunity are presented together without a fixed
batching delay. Each result resolves its own task's call. A later result remains eligible for
its own presentation. Exact output and verbatim results preserve their separate ordering.

**Unspecified:** whether a result arriving during generation must join a reply whose playback
has not started. Being received before playback is not itself a presentation receipt.

**Example:** Friday's and Saturday's confirmations are both ready when the frontend can
speak. It reports both in one reply. If Saturday's result arrives after Friday's reply starts
playing, Saturday remains available for a subsequent reply.

#### R3. The person interrupts a result

The frontend uses delivered content and the person's new input to decide which useful parts
of an ordinary result remain to be conveyed. No duration threshold alone makes an entire
result count as heard. After responding to the interruption, the frontend conveys relevant
missing information concisely, without automatically replaying the whole announcement. If the
person explicitly defers it, the application's policy governs returning to it.

History records only delivered words. Business actions are never repeated to reproduce an
announcement. Exact output retains the [delivery outcomes](#progress-and-exact-output) of
`ctx.say()` and is not automatically replayed; an upstream receipt does not establish downstream
hearing. Streamed text follows the same distinction between delivered and missing content.

**Example:** The person hears "Your Friday table is confirmed" but interrupts before the
reference number with "What's the address?". The frontend answers about the address and can
include the still-needed reference. It does not rebook or restart the whole confirmation.

#### R4. A result arrives after the call ends

Ending a call does not cancel backend work. A durable conversation binding retains committed
task and question references so another execution can inspect results or continue nonterminal work.
Transient speech queues are not recovered, and uncertain speech is not blindly replayed.

**Unspecified:** automatic publication of results and questions into a text thread after the
call ends, including which owner delivers them and what happens on delivery failure.

**Example:** The person hangs up before the restaurant confirms. The booking can still
finish and be inspected through a durable binding. Automatic text notification is unspecified.

### Stopping work

#### S1. The person speaks over the frontend

Playback stops according to the session's interruption policy. Remote work continues and its
result remains eligible for delivery. Handling the interruption does not wait for the backend.
A side question can be answered while the backend is still working.

**Example:** While a table search runs, the frontend says "I'm checking availability".
The person interrupts with "Do they have parking?". Speech stops according to voice policy,
the frontend can answer about parking, and the table search continues.

#### S2. Stop only one task

Cancellation targets the selected task, including when several tasks share one backend.
Other tasks keep running. Observed cancellation withdraws the canceled task's questions.

The frontend distinguishes confirmed cancellation, definite refusal and an uncertain outcome.
A lost reply does not prove the task stopped. If completion wins the race, the result describes
the completed work; the framework does not claim that cancellation undid it. The backend owns
how it handles a cancellation during a business step it cannot stop.

**Example:** Friday's and Saturday's bookings are pending. "Forget Saturday" requests
cancellation of Saturday only. Once cancellation is observed, Saturday's questions disappear;
Friday continues. If the cancel reply is lost, the frontend says cancellation is unconfirmed.

### Text bursts and mixed channels

#### T1. Several texts arrive before a reply

Each admitted message retains its content and identity. Successive details contribute to the
same effective request when they refer to the same work.

The frontend does not wait through a debounce period to discover whether more text is coming.
Endpoint queue, batch and live policies govern admission. They do not by themselves establish
that an earlier task was canceled. Automatic routing follows the rule in C1.

**Example:** The person sends "Book dinner Friday", "seven people" and "at eight" as
three messages before a reply. The effective request retains Friday, seven people and 8 pm.
The first message does not wait for a typing pause before it can be processed.

#### T2. Answer across channels

A typed answer to a spoken question, or a spoken answer to a text question, reaches the same
pending question when both channels share the conversation and authorized owner. Typed values
such as email addresses retain the person's exact words.

Changing channels does not create another question or duplicate the human message. Matching
wording in a different thread does not grant access to that thread's work.

**Example:** On a call, the frontend asks "What email should the confirmation go to?".
The person types "alex@example.com" into the same conversation. That exact text answers the
spoken question once. A question previously shown in text can likewise be answered on the call.

#### T3. The person types and speaks concurrently

Both admitted inputs are retained and handled in sequence. Neither is silently lost. A reply
accounts for both when both are available to it. Conflicting answers do not authorize two
incompatible business actions.

**Unspecified:** ordering between simultaneous channel inputs, handling of late speech
transcript revisions, and whether input arriving during generation revises the reply or
receives a subsequent reply.

**Example:** The person says "Seven people for Friday" while typing "Outside, please,
for Friday". Both inputs are retained as constraints on Friday's booking. If they instead
speak "Six" and type "Seven" for the same question, the unspecified ordering rule does not
authorize making two bookings.

#### T4. Text arrives while the frontend speaks

Typed input remains part of the conversation and receives a response. Remote work continues
unless the person also requests its cancellation.

**Unspecified:** whether typed input interrupts playback or waits for the utterance to finish.

**Example:** While the frontend speaks about parking, the person types "Is there step-free
access?". The typed question is retained and receives a response. Whether it immediately stops
the parking explanation is unspecified; it does not cancel the table search.

### Concurrency, failures and recovery

#### A1. Two answers compete for one question

The framework reserves the question against its latest state. It cannot consume the
question twice. A later correction remains distinct from duplicate forwarding.

**Example:** Friday's task asks "How many people?". A typed "Six for Friday" and a spoken
"Six for Friday" both try to answer it. Only one can consume the question; the second cannot
cause another booking.

#### A2. Identical wording asks a new question

Each question has its own identity. An answer reserved for an earlier question cannot
consume a later one. Replayed updates do not create new questions.

**Example:** A booking asks "Is that correct?" for a table at 7 pm, then asks the same words
after the time changes to 8 pm. An answer reserved for the 7 pm read-back cannot confirm the
8 pm read-back. Receiving the 7 pm update twice does not create two confirmation questions.

#### A3. Routing fails or selects invalid, foreign or stale questions

The framework keeps unresolved questions pending and allows clarification. It does not
guess a destination. With automatic routing disabled, explicit task selection remains
available.

**Example:** Friday's and Saturday's party-size questions are open, but the router returns
an unknown question ID for "Six for Friday". The framework sends neither task an answer and
keeps the questions pending so the frontend can clarify.

#### A4. One turn answers a question and requests unrelated work

The answer reaches its original task. A voice frontend can still start independent
work through another remote or local tool in the same reply.

**Example:** After Friday's task asks for the party size, the person says "Six for Friday,
and book a taxi there too". Friday receives the party-size answer, and the frontend can start
the taxi task in the same turn.

#### A5. The speaking agent lacks the remote tool

A recognized answer is retained. Dispatch waits until the active agent has a tool
with the original remote ID, endpoint and credentials. The tool name can change.

**Example:** A restaurant question has been presented, but a local agent without the
restaurant tool is now speaking. "Six for Friday" is recognized and retained. It is dispatched
to the original restaurant task when an eligible agent returns, rather than sent to the local
agent's unrelated tool.

#### A6. A VoiceTask or nested local interaction is active

Human turns in a VoiceTask belong to that temporary interaction. Earlier remote questions
stay pending. Nested output retains its original owner, and completing the temporary
interaction does not complete remote work.

**Example:** A remote restaurant task is waiting for a party size. A temporary VoiceTask
asks the person to choose the call's language. "English" answers the VoiceTask; it is not
forwarded as the restaurant's party size. The restaurant question remains pending afterward.

#### A7. An answer may have been admitted, but its acknowledgement is lost or the worker dies

Recovery restores committed request and question references and reconciles admission.
Uncertain business work is not blindly resent.

**Example:** The restaurant backend accepts "Six for Friday", but its acknowledgement is
lost and the frontend worker restarts. The new owner reconciles the saved request with that
task. It does not blindly send the same answer again or create another reservation.

#### A8. A terminal event races a stale poll or stream reconnect

An accepted terminal state cannot reopen. Partial artifacts are not fabricated into final
results. Closing a stream does not establish task completion.

**Example:** The backend reports the booking completed. A delayed poll then reports
"working". The framework keeps the booking completed. If an earlier broken stream contained
only "Your booking...", those words do not become a complete confirmation.

#### A9. A result overtakes progress, or many updates arrive

Obsolete queued progress is withdrawn. Useful ready updates can be batched. Silent updates
do not request speech; exact output keeps its order. A result still resolves its own task's call.

**Example:** "Checking availability" waits to be announced when the confirmed reservation
arrives. The obsolete progress is withdrawn and the confirmation can be presented. An admitted
exact message containing the reservation number still keeps its ordered delivery.

#### A10. Approval, refusal or changed arguments follow a read-back

No protected business action executes without approval for that exact operation. Approval
is consumed once. A refusal or side question does not authorize execution, and losing the
business reply does not authorize another effect.

**Example:** The person confirms a table for six at 7 pm. The booking changes to 8 pm with
a nonrefundable deposit. The earlier "yes" does not approve the changed operation. "No" or
"How much is the deposit?" does not authorize payment either.

#### A11. A task ID is unknown, ended or belongs elsewhere

Validation rejects unknown and foreign IDs before dispatch. An explicit follow-up to
finished work starts [new work](#select-work-through-the-same-tool). Saved references grant no
authority. Access requires the configured remote, conversation and current credentials. Distinct
remote identities at one URL remain separate.

**Example:** The frontend calls the restaurant tool with a task ID belonging to the taxi
backend. The framework rejects the call before sending anything. A saved restaurant task ID
also cannot be used from another conversation or without the required current credentials.

#### A12. A client disconnects, a lease is lost, shutdown begins or a checkpoint is refused

Local waiters settle and owned streams and tasks are cleaned up. An uncommitted
reservation is not acknowledged. Detaching an observer does not itself cancel remote work.

**Example:** A client closes its response stream while the restaurant search continues.
The local reader and stream resources are released, but the backend receives no implicit
cancellation. If saving an answer reservation fails, that reservation is not acknowledged as
committed.

#### A13. An A2A peer lacks private progress, exact-output or replay capabilities

Supported Messages, Tasks, questions and result parts retain their meaning. Unsupported
capabilities are reported explicitly. Authentication-required status is not a human
question.

**Example:** A stock A2A peer asks for a party size and returns a booking Task. Without
a downstream delivery receipt, the frontend cannot claim the person heard its confirmation.
An authentication challenge is not presented as a booking question.

#### A14. One backend stalls while other work continues

The frontend remains responsive. Eligible questions and results from other backends can
proceed under the presentation and follow-up rules; stalled work does not own the
conversational floor.

**Example:** Friday's restaurant search stops responding while Saturday's task asks for
a party size. The frontend can ask Saturday's question, take its answer and respond to local
questions without waiting for Friday's backend.
