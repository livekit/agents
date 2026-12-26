# Voice delegation findings

Docs-only input for review. Nothing here is implemented. A voice frontend delegated to a backend
agent in about 2,800 simulated support calls, and this page reports what it did. It proposes changes
that fit [Tasks and conversational A2A](a2a-tasks.md). Each section names the part of the task
proposal that it extends. Where current code can already cover a point, the section asks.

## Setup

- `livekit-agents` 2.0.0b2, one `AgentServer` with a voice frontend (`rtc_session`) and a
  backend endpoint (`a2a_session`, with its own `partition_key`).
- The frontend speaks with the caller and has one tool, a `RemoteAgent` for the backend. The
  backend holds the policy and the domain tools, and keeps its own history for the thread.
- Simulated callers on noisy phone audio, in three support domains. Each configuration ran two
  trials of 278 tasks (556 calls). Run-to-run noise is about 8 calls.

## 1. A write race inside the frontend's partition

Observed: the backend wrote to its own partition. Even so, 37 voice sessions in one run closed
with `version conflict on partition_key default`, and 8 closed with `storage unavailable` (503).
The same log shows the voice history rebasing (`voice history rebased on partition "default"`).
The conflicts came from the frontend's delegation call (`a2a.py`, `interaction.run`). So the
second writer was the `RemoteAgent` record in the caller's partition, not the backend.

Proposal:

1. By default, keep the delegation record and the voice history in different partitions.
2. Alternatively, retry the delegation write after a conflict, as the history save does.
3. When a delegation write fails on storage, fail that request and keep the voice session open.

Question: the storage retries and batch changes merged after 2.0.0b2 can already cover this.
When the history saves at the same time, does the current branch still raise a 409 from the
delegation write?

Fits: [Durability and deployment](a2a-tasks.md#durability-and-deployment) and
[session state](session-state.md).

## 2. The frontend needs task state, and a check on claims

Observed: while a task is open, the frontend's model cannot see whether the work is done. It
fills the gap with guesses, such as "your order is cancelled" or "I can connect you with a
human", before the backend answers. Our worker holds a reply sentence that states a result while
a task is open. With that hold off, the run lost 38 of 556 calls (445 to 407), even with a
stronger reasoning model on the frontend. Most of the lost calls were early hand-offs, and "done"
claims for steps that never ran.

Proposal:

1. Before each frontend model request, add one short note built from task state. It lists the
   open tasks with their state and latest progress. It also lists the tasks that finished in the
   last few minutes, each with a one-line result. Add the note per request, and keep it out of
   the saved history.
2. While at least one task is open, check each reply sentence before speech with a small model.
   The check asks one question: does this sentence state the outcome of an open task? If it
   does, say a neutral line instead. When the task completes, generate the reply again.
3. If no task is open, run no check.

Our hold matches English claim phrases, and that part must not ship. The check above uses task
state and a model judgment, so it works in any language and domain.

Fits: [Tool activity and frontend UI](a2a-tasks.md#tool-activity-and-frontend-ui). Since d40ec97,
the model reads each task's ID and request. This proposal adds the state, the progress and the
result.

## 3. One open request per task, not one task per turn

Observed: the delegation tool returns "The remote request is running" at once. The model reads
that as no progress, and it sends the request again on the next caller turn. The frontend sent
6.4 requests per call on average, and 26 in the worst call. In that call, it sent the same
cancellation seven times in one minute.

Proposal:

1. If a matching task is open when the model calls the delegation tool, continue that task
   (`CallAdmission::Continue`) with the new text as a follow-up message.
2. Reply with the open task's entry from section 2, such as "Already working on: ...".
3. If the caller moves on to something else, cancel the open task.

Fits: [Lifecycle and input](a2a-tasks.md#lifecycle-and-input). Its table says that progress
publishes an update on the same task, with no new task.

## 4. Progress the frontend can say

Observed: a backend turn often takes tens of seconds. The frontend repeats "I'm still waiting".
It cannot answer "how long?" In 21% of failed calls, the frontend said a "still waiting" line
three or more times. In passed calls, the share was 4%. Two of 19 wrong hand-offs came from
callers who asked for a supervisor because they got no status.

Proposal:

1. Give the backend a way to publish a short progress line on its current task.
2. Optionally, at the start of each tool, publish a line made from the tool's name.
3. The frontend shows the latest line in the note from section 2. If the caller asks, or after a
   few seconds of silence, the frontend says that line.

Fits: [Lifecycle and input](a2a-tasks.md#lifecycle-and-input) (progress events) and
[Tool activity and frontend UI](a2a-tasks.md#tool-activity-and-frontend-ui).

## 5. The caller's own words with each new request

Observed: the backend acted on the frontend's summary of the request. Summaries dropped or
changed details: a color, a size, a street suffix, the reason for a cancellation. One fix was to
send the last few caller turns, as speech-to-text heard them, with each request. It was one of
the changes that raised resolved calls by about two points.

For an answer to a backend question (`CallAdmission::Respond`), current code already sends the
admitted human words. Proposal: offer the same for new requests, as an option that attaches the
last few caller turns.

Fits: [Messages and A2A exposure](a2a-tasks.md#messages-and-a2a-exposure).

## Not a framework change

- Our first worker closed the session on any participant's exit. The backend's link is a
  participant, so calls ended in the middle of the work. By default, `RoomOptions.close_on_disconnect`
  closes the session only on the linked caller's exit. Delegation examples can rely on it.
- Phone audio: voice isolation tuned for telephony, together with adaptive interruption, raised
  resolved calls from 445 to 474 of 556. That is a docs recommendation (livekit/web#7819), not a
  change here.
