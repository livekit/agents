# Policy plans

A model that reads a whole policy on every request loses its place in a long procedure. It offers
a transfer while steps remain, or repeats a step it already did. A policy plan keeps the procedure
as data: the ordered steps of each situation, the tools that perform them, and the steps the person
does on their side. A tracker keeps which steps the conversation has done. The module is
`livekit.agents.beta.policy_plan`. It is a beta API.

## Where a plan comes from

- The delegate writes it. Add `ledger.plan_tool(tool_names)` (`write_plan`) to the agent that
  follows the procedure. It calls the tool when it starts a procedure from the policy, before the
  first step. `write_plan` refuses only a plan without steps or a step that names a tool the agent
  does not have.
- A [knowledge graph](knowledge-graphs.md) or a compiled map is prepared ahead of time:
  `TaskLedger(store, plan=graph.plan)`.

## Example

```python
from livekit.agents import Agent
from livekit.agents.beta.task_ledger import TaskLedger

# the delegate
ledger = TaskLedger(ctx.store, plans="required")
await ledger.require_plan(situation)  # the procedure this request belongs to
back_office = Agent(
    instructions=policy,
    llm=ledger.plan_llm(model),  # forces write_plan while the situation has no plan
    tools=[*tools, ledger.plan_tool([t.id for t in tools])],
)
async with ledger.track(ctx) as turn:
    result = await back_office.run(f"{ctx.message.text_content}\n\n{await ledger.plan_note()}")
    return turn.report(result)

# the frontend
ledger = TaskLedger(session_store, plans=True)
front = Agent(instructions=..., tools=[ledger.wrap(remote), ledger.person_step_tool()])
ledger.install(session)  # every request carries the procedure in progress
```

## How the tracker counts steps

- **Steps the agent does:** a successful tool result marks the first step that is not yet done and
  lists that tool, in the current procedure. The current procedure is the last one chosen or written,
  together with the procedures it requires. A failed result marks nothing.
- **Steps the person does:** the frontend records the step with `record_step` once the person tells
  it the result.
- **Steps with a condition:** a step whose `if` names a tool's result field (`at_least` the sum of
  other fields, or `equals` a value) applies only when the latest result of that tool satisfies it.
  `after` names the steps that must come first.
- **Where plans live:** plans and progress are events in the thread's database
  (`agent_plan_progress`). Both sides of a thread read them, and no other thread can see them.

`plans="required"` makes the delegate write a plan. After `require_plan(situation)`, each request
that offers `write_plan` while the situation has no plan forces the tool, at most twice per
situation. `plans=True` never forces.

## What reads the plan

- The frontend's request note (`install`) and `plan_note()` show each active procedure, its done
  and remaining steps, and its transfer conditions.
- `ApprovalCheck(policy_context=lambda name, args: tracker.approval_context())` gives a checked call
  the remaining steps and the transfer conditions beside the policy.
- `PolicyPlan.followups_for(tool, result)` returns the follow-ups whose conditions hold on a tool's
  result. A prepared plan uses it to attach the next step to that result.
