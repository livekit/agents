# Delegation scenarios

The delegation suite checks that a frontend agent can hand work to backend agents over A2A while the person keeps talking or writing to it. Every agent is a real `AgentServer` process with SQLite storage and A2A, a call carries real audio through a local `livekit-server`, and only speech (tones) and model output are scripted. The scenarios are in `test_{call,backends,text,recovery}.py`: one backend on a call; several backends and chains; text, alone or with a call on one conversation; crashes, restarts, stalls and model mistakes. The harness is in this folder: `__init__.py` (what a test touches), `director.py` (the delegation's script service, built on `../framework/script.py`: answers every model request and backend tool step, and writes them to the test's timeline) and `policy.py` (the default rules every model answers by). Every agent process runs `agent.py`, whose models and tones come from `../framework/scripted.py`; it alone knows the framework's tools and routing prompts. Case IDs such as Q1 come from `docs/delegation.md`.

## Run

The calls need `livekit-server` v1.14.0 or later on `PATH`. An older server gives a call no thread (livekit/livekit #5160), which five scenarios need: four put a call on an existing conversation, and one delegates on a call to a backend in the frontend's worker, which refuses a call without a thread.

```sh
# one file
uv run --no-sync pytest tests/e2e/delegation/test_call.py --e2e
# one scenario, by name or by case ID
uv run --no-sync pytest tests/e2e/delegation/test_call.py::test_q7_a_cut_off_question_is_asked_again --e2e
uv run --no-sync pytest tests/e2e/delegation/test_call.py --e2e -k q7
# everything
uv run --no-sync pytest tests/e2e/delegation/test_{call,backends,text,recovery}.py --e2e
```

Each scenario owns its processes, ports and directories, so scenarios run in parallel. A scenario takes about 13 s on its own (5 to 28 s) and there are 129, so the four files take about 28 minutes one after another; `-n 8` runs them in about 5 minutes. Add `--basetemp <dir>` to keep every process log in a known place.

The run ends with a `delegation scenarios` table of file, case ID, name, result and a `choice` scenario's stated choice; `error` means setup or teardown failed, such as a scripted model that could not act after the test body ended or an unused override.

## Read a failure

A failed scenario prints the test's `timeline` of every event in seconds since the test began (what the person said, heard, typed and read; model requests, `asked:` with their last item, and replies; backend tool steps; each message a task received, with its number and ID; kills, restarts, pauses and skips), then each agent's last log lines. Read it from the end: the assertion says what the test waited for (each wait is bounded at 20 s and ends at once when an actor failed). `replies [] (no rule fits)` marks a model request no default rule fits, which is often where a framework finding starts; `replied with a call to a request that allowed no tool call` marks a call the model could not make there; a `FAILED:` line from the script service means a request a real provider would refuse.

Each agent's `started, logs in <dir>` line names its directory: `app-N.log` for each start and a backend's SQLite store under `threads/`; `E2E_LOG_LEVEL=debug` adds the SDK's debug lines.

## Write a scenario

A scenario takes the `delegation` fixture, declares the backends, starts a call or a chat, says what the person says and what each backend's tool does, and asserts what the person hears or reads and what each backend received.

```python
async def test_q7_a_cut_off_question_is_asked_again(delegation: Delegation) -> None:
    """The person talks over the backend's question to ask about breakfast. They hear that answer
    and the question once more, and can then answer it."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask("Which day would you like to fly out to Lisbon?")

        speech = await call.hearing()
        await speech.heard("Which day")
        await call.say("Is breakfast included?", reply="Breakfast is included.")
        assert await call.hear() == (
            "Breakfast is included. Which day would you like to fly out to Lisbon?"
        )

        await call.say("Tuesday", answers=flight)
        assert await flight.received() == ["Book a flight to Lisbon", "Tuesday"]
```

```python
async def test_a_backends_question_is_answered_in_text(delegation: Delegation) -> None:
    """The backend asks for a day, and the person types "Tuesday". The same booking gets the answer,
    and the person reads that it is done."""
    flights = delegation.backend("flights")
    async with delegation.chat() as chat:
        await chat.send("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask("Which day do you fly out?")
        assert await chat.read() == "Which day do you fly out?"

        await chat.send("Tuesday", answers=flight)
        assert await flight.received() == ["Book a flight to Lisbon", "Tuesday"]
        await flight.finish("Your flight to Lisbon is booked.")
        assert await chat.read() == "Your flight to Lisbon is booked."
```

Name the test `test_<case>_<behavior>` for a doc case (`test_q7_…`, `test_a12_…`) and `test_<behavior>` otherwise; the result table reads the case ID from the name. Give it a docstring of at most two short sentences: the situation as the person lives it, then what must happen.

`Delegation`:

- `delegation.backend(name, inbox="queue", calls=())` declares a backend (next section). The delegation starts on the first `call()`, `chat()` or `thread()`, so declare every backend before that.
- `async with delegation.call() as call:` puts the person on a call with the frontend; `async with delegation.chat() as chat:` has them write to its text door.
- `thread = await delegation.thread()` makes a conversation that `delegation.call(thread=thread)` and `delegation.chat(thread=thread)` share, and that a second call can join after the first hung up.
- `delegation.requests(agent)` lists every model request of an agent (`FRONTEND` or a backend; not its router) so far, oldest first: each request's `shown` is every message as `"role: text"` and every tool output as `"output: text"`, and its `tool_choice` is `"none"` when it forbids a tool call.
- `await delegation.told(agent, text)` returns once a request of that agent's model showed `text`. Assert text the framework writes itself this way when the person need not hear it.

The person's words carry their meaning as keyword arguments of `Call.say` and `Chat.send`. The scripted models act on that meaning; the framework still has to show them everything else. Words with no meaning fail the test at once.

- `starts=backend` (or several backends): start new work on that backend.
- `answers=task`: answer that task's question. `changes=task`: change its request. `cancels=task`: cancel it. Each also takes several tasks.
- `approves=task`: answer that task's read-back with a yes. An answer given with `answers=` does not approve it.
- `reply="..."`: the frontend answers with these words and starts nothing.
- `unclear=True`: the words could answer several open questions, so the router says unclear.

The models tell intents apart by the exact words and how many times the person said them, so use distinct words for distinct intents. A delegation can use up to 19 distinct spoken phrases (one tone each); typed words need no tone.

`Call`, the framework's caller with what the person's words mean:

- `await call.say(text, **meaning)` returns once the audio played and the frontend took the words as the person's latest message.
- `async with call.speaking(text, **meaning):` runs the block while the person speaks, for events during their words.
- `await call.hear()` returns the next utterance the person heard whole, passing over the frontend's acknowledgement of new work ("One moment.").
- `speech = await call.hearing(within=...)` returns the next utterance as it starts; `await speech.heard("Which day")` returns once those words were heard, the moment to cut in.
- `await call.acknowledgement()` returns the acknowledgement as it starts, for backend events that land during it.
- `await call.hears_nothing(seconds)` asserts a quiet window; an utterance that started before it and no step read counts too, so read what the person is due first (`acknowledgement()` for a "One moment."); `call.talked_over()` lists when the frontend played audio over the person.
- `call.heard` is every utterance the person received, in order, including an acknowledgement `hear()` passed over.

`Chat`, the framework's chat with what the person's words mean:

- `await chat.send(text, **meaning)` returns once the frontend admitted the message, without waiting for its reply.
- `await chat.read()` returns the next text the person reads from any reply: a progress note, a question, a result or a failure.
- `chat.updates` is every streamed update of every reply in arrival order, each with its text, task state, progress flag and reply number; `read()` takes the readable ones from it in order.

`Backend` and `Task`:

- `task = await backend.task()` is the next task the backend received, in arrival order; `backend.tasks` holds every task by its A2A ID.
- The test gives the task's tool its steps: `await task.work(seconds)` (keep working, report nothing), `await task.update(text)` (report progress), `await task.ask(question)` (return `InputRequired`), `await task.finish(result)`, `await task.fail(reason)` (return `Failed`, so the task fails), `await task.delegate(nested_backend, request)` (hand a request to a nested backend) and `await task.propose(action)` (hand the backend's model an action for its protected tool). Each returns once the tool took the step.
- A proposed action runs behind the framework's approval gate: the backend's model calls its `needs_approval` tool `act`, the person hears the read-back `"<action>?"`, and the tool runs only on a repeat of that call after the person approved it, then takes the task's next steps. `task.acted` lists every action it ran.
- `await task.received()` is every message that reached the task, once each utterance aimed at it arrived (or 20 s passed). `await task.received(now=True)` is what reached it by now, to assert that something did not arrive.
- `task.runs` lists the call ID of each run of the backend's tools for the task, to assert how many times a tool ran.
- `await task.state()` and `await task.reached("canceled")` read the task's A2A state from the backend's store, `await task.failure()` the text it failed with; `await task.cancelled()` waits until the backend tool saw its run cancelled, and `await task.queued()` until a message for the task waits in the store for its turn.

## Add a topology

- **A backend**: `flights = delegation.backend("flights")`. The backend is its own process. The frontend can call every backend that no other backend calls.
- **A backend in the frontend's worker**: `delegation.backend("flights", worker=FRONTEND)`. The frontend's process serves it on its own `AgentServer`, in a partition named after the backend, and reaches it by its endpoint, as the examples reach their backend; its tasks are read from the frontend's store. It calls no nested backend, no backend calls it, and `kill`, `restart`, `pause` and `shut_down` need a backend in its own process.
- **A chain**: `payments = delegation.backend("payments")`, then `flights = delegation.backend("flights", calls=[payments])`; backends start callees first. `await flight.delegate(payments, "Charge 240 euros for the Lisbon flight")` makes the flights backend's model call the payments backend, and `charge = await payments.task()` is the lower task. The person can answer it directly (`answers=charge`); the answer travels through the middle backend by the IDs each model was shown.
- **Inbox modes**: `delegation.backend("flights", inbox="live")`, `"queue"` (the default) or `"batch"`; `@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])` runs one scenario on each. A `queue` or `batch` backend takes one turn at a time: a message for one of its tasks arrives only once the tool of the task before it returned (`ask`, `finish` or `fail`), also when that task was canceled.
- **The frontend's text inbox**: `delegation.frontend_inbox = "live"`, set before the delegation starts. The default is `"queue"`.
- **LiveKit Cloud**: `delegation.cloud = True`, set before the delegation starts, runs every agent against the configured project (`start_app(..., project=True)`): its rooms, endpoint routing and AgentDB, where the harness also creates the conversation, reads each task and deletes the conversation at the end. Without `LIVEKIT_URL`, `LIVEKIT_API_KEY` or `LIVEKIT_API_SECRET` the scenario skips. The scenario is red on LiveKit Cloud today: the frontend commits a storage run for each event a backend streams back, about 1.5 s each on AgentDB, so the caller hears the six-word result about 25 s late.
- **A backend tool that cannot stop**: `delegation.backend("flights", finishes_when_cancelled=True)` keeps taking its steps after a cancel, as a business step already under way.

## The default rules

Every model answers by the default rules in `policy.py` unless the scenario overrides its reply (next section). A rule reads only text the scenario put in the request (the person's words, what a backend's tool produced, a request or action a tool handed over) and the chat roles, never the framework's wording. The first rule that fits gives the reply; none fitting gives an empty reply, which the timeline shows as `replies [] (no rule fits)`. `agent.py` turns the replies into the framework's tool and routing calls. It also names the framework's notes at the end of a frontend request and hands the rules what they say as plain facts, which the timeline shows after `asked:` as `(notes: ...)`: `forwarded`, the tools the session already forwards the words to, and `mentioned`, the questions the list of open tasks only mentions.

The frontend's model:

1. Acts on the person's latest words if nothing answered them yet: words that answer or change a task go to that task (or the task above it that the frontend called), words that cancel a task cancel it, words that start work call that backend, else it says the `reply`, then each result or failure the request shows after those words and it has not said, then each question the request gives to ask and it has not said. When the request says the session forwards the words to a tool by itself (`forwarded`), it does not call that tool; with no other call, reply, result or question to give, it says "One moment.". It names a task by its ID only once its request showed that ID.
2. Says what a backend's tool produced (a question, update, receipt, result or failure) that it was shown and has not said, in the order shown. A question the list of open tasks only mentions (`mentioned`) is not asked again, here or in rule 1.
3. Says the output of a call that failed or that cancels a task, as it was shown, once, unless it holds text a tool produced, which rule 2 says.
4. Says "One moment." to the output of a call that names no task, the call that starts new work.

A backend's model:

1. Calls `act` again, unchanged, when the person approves its proposed action.
2. Sends the person's words for a task it started on a nested backend to that task.
3. Says "Noted: <words>" to a change while its tool holds the task.
4. Hands any other message to its tool, `work`.
5. Calls the nested backend with a request its tool handed over.
6. Calls `act` with an action its tool proposed.
7. Says what its tool produced (an update, receipt, result or failure) that it has not said.

A router:

1. Input routing: words marked `unclear=True` are unclear; else they answer the presented questions the tasks they answer asked.
2. Call routing: a call that names a task, or carries words meant for one, responds with the answer that task holds when it is these words, else continues it; any other call is new work.

No rule reads text the framework writes itself. Rule 3 repeats a failed call's or a cancel's output whatever it says, so a scenario that then asserts silence hears that outcome first; assert any other such text with `await delegation.told(FRONTEND, text)`.

## Make a model misbehave

```python
# the frontend starts the flight twice in one turn
request = {"start": "flights", "request": "Book a flight to Lisbon"}
delegation.override(FRONTEND, request, request)
# the backend's model calls its tool again to answer its tool's update
work = {"call": "work", "arguments": {"request": "Book a flight to Lisbon"}}
delegation.override("flights", work, shown="Searching flights to Lisbon.")
```

An override replaces the default rules for one model, and wins over them. A part is text; a call of a backend's own tool (`{"call": "work" or "act", "arguments": {...}}`); an intent the test app turns into the framework's call (`{"start": backend, "request": words}`, `{"send": backend, "request": words, "task": id}`, `{"cancel": backend, "task": id}`); or, with `router=True`, which overrides the agent's router, a verdict or a raw routing call. A backend's name overrides that backend's model. Three forms:

- `delegation.override(agent, *parts)` answers the agent's next request; one no request used fails the test at teardown.
- `delegation.override(agent, *parts, shown=text)` answers its next request that shows `text`; it is no error if none comes, since whether the framework asks that model is the framework's behaviour.
- `delegation.override(agent, *parts, repeat=True)` answers every later request, after the one-turn overrides, until the test ends.

## Cross a long timer and inject a failure

- `await delegation.skip(seconds)` moves the host clock of every agent process forward at once, in 2 s steps, so leases and timeouts expire as they would after that long; storage reads the same clock. Skip only after every process and session the scenario needs is up: a clock created after a skip does not see it. Name the timer you cross with a constant that points at its source.
- `await delegation.kill(backend)` crashes the backend's process; `await delegation.restart(backend)` starts it again with its data, at the same address. Pass `FRONTEND` (from `__init__.py`) for the frontend.
- `delegation.pause(backend)` freezes its processes, as a hung host: its connections stay open and nothing answers. `delegation.resume(backend)` wakes them.
- `delegation.shut_down(backend)` starts a clean shutdown, as a deployment's stop does; `await delegation.exited(backend)` waits for its end.

## Rules a scenario follows

- Real processes and real latency; a wait is as long as the timer it crosses.
- One linear test body through `Delegation`, `Call`, `Chat`, `Backend` and `Task`; no script or policy branch for one scenario.
- A model sees only what the framework shows it, never a task ID or a question; a backend tool reports progress only on `task.update(...)`.
- A red stays red: no `xfail`, weaker assertion, added wait or policy trick; report the cause.
- Assert what `docs/delegation.md` requires through what the person hears or reads, what a model was told (`told`), what a backend received and its store, never logs or model wording.
- Where the contract leaves an outcome open, accept every allowed one or mark the stated one with `@pytest.mark.choice("<clause and what it leaves open>")`; a red `choice` row questions the contract, not the code.
