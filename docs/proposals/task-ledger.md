# The task ledger: one page

A voice agent that delegates work to a backend agent has two brains. The fast one talks to the
caller. The slow one reads the policy and calls the tools. Between a request and its answer, the
fast brain cannot see what the slow brain is doing. The task ledger closes that gap. It is one
table, written by the framework from task events, that both agents read.

## What goes wrong without it

The numbers come from about 2,800 simulated support calls on a delegating voice agent
(`voice-delegation-findings.md`).

- The fast brain states results that have not happened. It says "your order is cancelled" while
  the cancellation is still running. A hold on such sentences was worth 38 calls in 556.
- The fast brain resends the same request. The delegation tool answers "the remote request is
  running", the model reads that as nothing, and sends the request again on the next turn. The
  average was 6.4 requests per call, and one call sent the same cancellation seven times.
- The fast brain has nothing to say while it waits. In 21% of failed calls it said "still waiting"
  three or more times. Callers asked for a supervisor because they got no status.
- The fast brain never learns that a step failed, so it cannot tell the caller.

## What the ledger is

One row per delegated task, in the thread's database. A row holds the request in the caller's
own words and the state: submitted, working, input-required, completed, failed or cancelled. It
holds the open question and the answer once given. It holds the latest progress line, the result
or the failure reason, and the tools that ran, as names only. Rows are written in independent
transactions, so a row outlives the turn that wrote it.

## How each brain uses it

The slow brain wraps its turn in `ledger.track(ctx)`. On entry, the framework records working.
During the turn, it records each progress line. When the agent needs input, it records the
question. On completion, it records the result. On an error, it records the failure. The agent
code does not write facts.

The fast brain gets two things. The first is a delegation tool from `ledger.wrap(remote)`. That
tool returns the ledger entry as the tool result instead of "running". When the model repeats a
request, the tool continues the open task instead of starting a new one. The second is
`ledger.install(session)`, which adds one short note to every model request. The note lists the
open tasks with their state, question and progress. It also lists the tasks that finished in the
last few minutes with their result or failure. The note is the last system message and is never
saved to history, so it is always current and never stale in the record.

An optional evidence check holds a reply sentence whose numbers or ids appear nowhere in the
ledger or in the agent's own tool outputs. It has no list of English phrases, so it works in any
language. The model-based check asks whether a sentence states the outcome of an open task. That
check is the next step and is not in this change.

## What a caller hears instead

- While the work runs, the caller hears "I am moving that appointment now."
- When the backend asks a question, the caller hears "Which morning next week?"
- When the backend completes, the caller hears "Done. Tuesday the 23rd at nine."
- When the backend fails, the caller hears "That did not go through. The clinic system rejected
  the time. Shall I try another?"

There is no claim before the fact, no repeated request, and no silence without a status.

## How to adopt it

```python
# slow brain
async with ledger.track(ctx) as turn:
    return turn.report(await agent.run(ctx.message))

# fast brain
agent = Agent(instructions=..., tools=[ledger.wrap(remote)])
ledger.install(session, evidence_check=True)
```

## Status

Opt-in, in `livekit.agents.beta.task_ledger`. No core or generated code changes. Twenty-five
unit tests over a real SQLite thread store. It is not yet exercised end to end through a voice
session with an in-process peer. That test is the next step before anyone adopts it. The design
fits the lifecycle and the frontend sections of `a2a-tasks.md`.
