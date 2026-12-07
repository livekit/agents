# E2E journeys

Real processes, sockets and services that fake ports and the DST cannot model. This folder is
collected only with `--e2e`:

```sh
uv run --no-sync pytest tests/e2e --e2e
uv run --no-sync --env-file project.env pytest tests/e2e --e2e   # with the live journeys
```

Each test states its prerequisites, actions, expected outcomes and bounds
(`docs/internals/testing.md`, "E2E contracts"). Business effects are checked through recorded
service calls or authoritative state, delivery through what the caller observed; never through
logs or model text. There are no retries, except a delegation's start (below); every action
is bounded.

The `e2e` fixture runs ordinary application modules from `apps/` and owns their processes,
text clients and RTC callers. Correctness apps use scripted models and deterministic speech;
application logic, native execution, storage and transports remain real. Restart preserves
the app's data directory and creates a fresh process.

```python
async def test_a_spoken_reply(e2e):
    app = await e2e.start_app("tests.e2e.apps.voice_conversation", voice=True)
    async with e2e.voice_client(app) as caller:
        await caller.say("what time is it")
        reply = await caller.hear()
        assert reply.text == "it is noon"
        assert reply.audio_seconds > 0
```

Use `e2e.text_client(app)` for an owned public AgentClient, `app.restart()` for a graceful
restart and `app.kill()` followed by `app.start()` for a crash. Apps export their ordinary
AgentServer as `server`. A text app serves local HTTP without registration; a voice app joins
the isolated SFU. Keep those apps separate when the local SFU has no HTTP-door registration.
An external ASGI application exports `create_app(url)`; the runner supplies its bound base URL
and serves it in a process that imports no LiveKit SDK. `apps/stock_a2a.py` uses the upstream
A2A SDK's executor, task store and HTTP/SSE routes. `test_stock_a2a.py` delegates to it through
an ordinary RemoteAgent tool and resumes its input-required task after frontend restart.
`apps/adk_peer.py` uses ADK's ordinary agent, tool and
[A2A server API](https://adk.dev/a2a/quickstart-exposing/) with scripted inference. Pass
`python=` to `start_app()` when the peer needs its own dependency environment.
The shared `framework/media.py` also supplies the v1 compatibility speech fixtures.
See the [framework design](../../docs/proposals/e2e.md) for provider and acceptance policies.

An unmodified application, such as an example, runs under a provider mode:
`start_app(module, path=example_dir, providers=Providers(script, config))` replaces
`inference.LLM`, `llm="<model>"` strings, `inference.STT` and `inference.TTS` before the module is
imported, in every process of the app (`framework/provider_site/sitecustomize.py`). The script
module (`scripts/`) answers each model request from its content and tools and fails on anything
it was not written for; its models' requests are journaled to the app's `models.jsonl`.
`Providers(..., live_models=True)` keeps the application's own models and replaces only speech.
`project=True` runs the app against the configured project (`LIVEKIT_URL`, key and secret)
instead of the isolated SFU: its rooms, Cloud endpoint routing and AgentDB. An application
whose voice job delegates to its own endpoints needs it, and a call's dispatch carries its
thread with `voice_client(app, thread_id=...)`.

The deterministic exact-output journey uses an explicit `ToneTTS` leg to own the requested
words. Realtime sessions require an explicit TTS leg or registered custom TTS node for
`ctx.say`; a generative realtime request cannot promise exact words. Ordinary `session.say`
keeps its separate realtime convenience behavior. The correctness journey runs without
`--live-models`; real-model conversational acceptance remains an additional run.

## Delegation scenarios

The delegation suite checks that a front desk agent can hand work to desk agents over A2A while the person keeps talking or writing to it. Every agent is a real `AgentServer` process with SQLite storage and real A2A between them, and a call carries real audio through a local `livekit-server`; only speech (tones) and model output are scripted. Every model reply and every desk tool step takes real time, and a scripted model acts only on what the framework shows it, so a scenario fails at the point where a real model would be stuck.

The scenarios are in `test_delegation_call.py` (a call with one desk), `test_delegation_desks.py` (several desks and chains), `test_delegation_text.py` (text, and a call and text on one conversation) and `test_delegation_recovery.py` (crashes, restarts, stalls and model mistakes). The harness is the `framework/delegation/` package: `__init__.py` (what a test touches), `director.py` (the service that answers every model request and desk tool step, and keeps the timeline) and `policy.py` (what a sensible model does with each request); `apps/delegation_agent.py` is the one application every agent process runs. Case IDs such as Q1, C3 or A12 come from `docs/delegation.md`.

### Run

The calls need a `livekit-server` that accepts the `webtransport` setting (built from livekit master; the Homebrew release refuses it) first on `PATH`. If you keep it in `.tools/`:

```sh
export PATH="$PWD/.tools:$PATH"
# one file
.venv/bin/python -m pytest tests/e2e/test_delegation_call.py --e2e -q -p no:cacheprovider -n 8
# one scenario, by name or by case ID
.venv/bin/python -m pytest tests/e2e/test_delegation_call.py::test_q7_a_cut_off_question_is_asked_again --e2e -q -p no:cacheprovider
.venv/bin/python -m pytest tests/e2e/test_delegation_call.py --e2e -q -p no:cacheprovider -k q7
# everything
.venv/bin/python -m pytest tests/e2e/test_delegation_{call,desks,text,recovery}.py --e2e -q -p no:cacheprovider -n 8
```

Each scenario owns its agent processes, ports and directories, and each pytest worker runs its own SFU for each file, so scenarios run in parallel. On a 10-core machine `-n 8` is the ceiling: with more workers, delegations time out while they start. Never run two suite runs at once; together they count as more workers. Add `--basetemp <dir>` to keep every process log in a known place.

The run ends with one markdown table, `delegation scenarios`: the file, the case ID (empty for a scenario that is not a doc case, such as a race on a real call), the scenario name, the result, and in `Contract` the choice a `choice` scenario states (rule 10). `error` means the setup or teardown failed, for example a scripted model that could not act after the test body ended, or an override no request used.

`test_delegation_getaway_live_models.py` runs `examples/getaway` unmodified with real models through LiveKit Inference. It needs `--live-models` and inference credentials (`LIVEKIT_INFERENCE_API_KEY` and `LIVEKIT_INFERENCE_API_SECRET`, or `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`), spends real model requests and takes minutes. Run it on request, not as part of the suite.

### Read a failure

A failed scenario prints a `timeline` section. It holds every event on one clock, in seconds since the delegation was made: what the person said, heard, typed and read; each model request (`asked:` with the request's last item) and reply; each desk tool step; each message a desk received, with the task's number and ID (`flights#1 (AST_…) received 'Book a flight to Lisbon'`); kills, restarts, pauses and skips. Below it come the last lines each agent process logged, without WebRTC lines.

Read it from the end. The assertion says what the test waited for (`the person heard nothing within 20.0 s`). A `FAILED:` line from the director means a scripted model could not act on what it was shown, and says why: the framework did not show it a task ID, a question or a tool it needed. That is a finding about the framework, not about the test. Then find the last event that happened as expected and the first one that did not.

Each agent's `started, logs in <dir>` line names its directory. Its full log is `app-1.log` there, and each restart writes the next `app-N.log`. A desk's SQLite store is under `threads/` in the same directory. Run with `E2E_LOG_LEVEL=debug` in the environment to have every agent log the SDK's debug lines.

Every wait is bounded at 20 s, and stops at once when a scripted model failed.

### Write a scenario

A scenario is one linear test body that takes the `delegation` fixture. It declares the desks, starts a call or a chat, says what the person says and what each desk's tool does, and asserts what the person hears or reads and what each desk received.

```python
async def test_q7_a_cut_off_question_is_asked_again(delegation: Delegation) -> None:
    flights = delegation.desk("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask("Which day would you like to fly out to Lisbon?")

        speech = await call.hearing()
        await speech.heard("Which day")
        await call.say("Is breakfast included?", reply="Breakfast is included.")
        assert await call.hear() == "Breakfast is included."
        assert await call.hear() == "Which day would you like to fly out to Lisbon?"

        await call.say("Tuesday", answers=flight)
        assert await flight.received() == ["Book a flight to Lisbon", "Tuesday"]
```

```python
async def test_a_desks_question_is_answered_in_text(delegation: Delegation) -> None:
    flights = delegation.desk("flights")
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

Name the test `test_<case>_<behavior>` when it covers a doc case (`test_q7_…`, `test_a12_…`), and `test_<behavior>` otherwise. The result table reads the case ID from the name.

`Delegation`:

- `delegation.desk(name, inbox="queue", calls=())` declares a desk; see the next section. The delegation starts on the first `call()`, `chat()` or `thread()`, so declare every desk before that.
- `async with delegation.call() as call:` puts the person on a call with the front desk. `async with delegation.chat() as chat:` has the person write to the front desk's text door.
- `thread = await delegation.thread()` makes a conversation that `delegation.call(thread=thread)` and `delegation.chat(thread=thread)` share, and that a second call can join after the first one hung up.

The person's words carry what they mean, as keyword arguments of `Call.say` and `Chat.send`. The scripted models act on that meaning; the framework still has to show them everything else.

- `starts=desk` (or several desks): start new work on that desk.
- `answers=task`: answer that task's question. `changes=task`: change that task's request. `cancels=task`: cancel it. Each also takes several tasks.
- `reply="..."`: the front desk answers with these words and starts nothing.
- `unclear=True`: the words could answer several open questions, so the router says unclear.

The models tell intents apart by the exact words and how many times the person said them. Use distinct words for distinct intents. A delegation can use up to 19 distinct spoken phrases (one tone each); typed words need no tone.

`Call`:

- `await call.say(text, **meaning)` returns once the audio played and the front desk took the words as the person's latest message.
- `async with call.speaking(text, **meaning):` runs the block while the person speaks, for events that land during their words.
- `await call.hear()` returns the next utterance the person heard whole. The front desk's acknowledgement of new work ("One moment.") is passed over.
- `speech = await call.hearing(within=...)` returns the next utterance as it starts; `await speech.heard("Which day")` returns once those words were heard, which is the moment to cut in.
- `await call.acknowledgement()` returns the acknowledgement as it starts, for desk events that land during it.
- `await call.hears_nothing(seconds)` asserts a quiet window; `call.talked_over()` lists when the front desk played audio over the person.

`Chat`:

- `await chat.send(text, **meaning)` returns once the front desk admitted the message, without waiting for its reply.
- `await chat.read()` returns the next text the person reads from any reply: a progress note, a question, a result or a failure.

`Desk` and `Task`:

- `task = await desk.task()` is the next task the desk received, in arrival order. `desk.tasks` holds every task by its A2A ID.
- The test gives the task's tool its steps: `await task.work(seconds)` (keep working, report nothing), `await task.update(text)` (report progress), `await task.ask(question)` (return `InputRequired`), `await task.finish(result)`, `await task.fail(reason)` (return `Failed`, so the desk's task fails) and `await task.delegate(lower_desk, request)` (hand a request to a lower desk). Each returns once the tool took the step.
- `await task.received()` is every message that reached the task, once each utterance aimed at it arrived (or 20 s passed). `await task.received(now=True)` is what reached it by now; use it after an event that closes the window, to assert that something did not arrive.
- `await task.state()` and `await task.reached("canceled")` read the task's A2A state from the desk's own store; `await task.failure()` reads the text it failed with; `await task.cancelled()` waits until the desk tool saw its run cancelled.

### Add a topology

- **A desk**: `flights = delegation.desk("flights")`. Every desk is its own process. The front desk can call every desk that no other desk calls.
- **A chain**: `payments = delegation.desk("payments")`, then `flights = delegation.desk("flights", calls=[payments])`. Desks start callees first. In the scenario, `await flight.delegate(payments, "Charge 240 euros for the Lisbon flight")` makes the flights desk's model call the payments desk; `charge = await payments.task()` is the lower task. The person can answer the lower task directly (`answers=charge`); the answer travels through the middle desk by the IDs each model was shown.
- **Inbox modes**: `delegation.desk("flights", inbox="live")`, or `"queue"` (the default) or `"batch"`. Use `@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])` to run one scenario on each. A `queue` or `batch` desk takes one turn at a time: a message for one of its tasks arrives only once the tool of the task before it returned (`ask`, `finish` or `fail`), also when that task was canceled.
- **The front desk's text inbox**: `delegation.front_inbox = "live"`, set before the delegation starts. The default is `"queue"`.
- **A desk tool that cannot stop**: `delegation.desk("flights", finishes_when_cancelled=True)` keeps taking its steps after a cancel, as a business step that is already under way.

### Make the model misbehave for one turn

The default policy answers every request as a sensible model would. To make one model do something else once, override its next reply:

```python
request = {"call": "flights", "arguments": {"request": "Book a flight to Lisbon"}}
delegation.override(FRONT, request, request)  # the front desk calls the tool twice in one turn
```

A part is either text or `{"call": tool, "arguments": {...}}`. `delegation.override(FRONT, ..., router=True)` overrides the front desk's router instead, and a desk's name overrides that desk's model. Each override is used once, by the next request of that agent and role, and one no request used fails the test at teardown; the policy answers every other request.

### Cross a long timer and inject a failure

- `await delegation.skip(seconds)` moves the host clock of every agent process forward at once, in 2 s steps, so leases and timeouts expire as they would after that long; storage reads the same clock. Skip only after every process and session the scenario needs is up: a clock created after a skip does not see it. Name the timer you cross with a constant that points at its source.
- `await delegation.kill(desk)` crashes the desk's process; `await delegation.restart(desk)` starts it again with its data, at the same address. Pass `FRONT` (from `framework/delegation/__init__.py`) for the front desk.
- `delegation.pause(desk)` freezes its processes, as a hung host: its connections stay open and nothing answers. `delegation.resume(desk)` wakes them.
- `delegation.shut_down(desk)` starts a clean shutdown, as a deployment's stop does; `await delegation.exited(desk)` waits for its end.

### Rules a scenario follows

1. **Real processes.** Every agent runs as a real process with real storage, A2A and audio. Do not fake anything inside an agent process; only speech and model output are scripted.
2. **Real latency.** Every model reply and every tool step takes time. Do not make a model instant. Make a wait as long as the framework timer it must cross, and no longer.
3. **One linear test body.** The test says what the person and each desk do, in order, and asserts what the person perceives and what each desk received. No script module or policy branch for one scenario.
4. **A model sees only what the framework shows it.** Give the person's intent through `starts=`, `answers=`, `changes=`, `cancels=` and `reply=`. Never hand a model a task ID or a question; if the framework did not show it, the scenario fails there, and that is the finding.
5. **A desk tool does not help the framework.** A tool reports progress only when the scenario says `task.update(...)`; by default it waits silently, as a slow backend does.
6. **No xfail.** A scenario that fails is red in the result table; the red rows are the work left.
7. **One timeline.** Drive everything through `Delegation`, `Call`, `Chat`, `Desk` and `Task`, so each event lands on the timeline a failure prints.
8. **Write what the contract says.** Assert the behavior `docs/delegation.md` requires, through what the person hears or reads, what a desk received and the task state in a desk's store; never through logs or model wording.
9. **A red stays red.** When a scenario fails for a framework reason, do not weaken its assertion, add a wait or teach the policy a trick to make it pass. Report the cause.
10. **Do not pin what the contract leaves open.** Where the contract says Unspecified or leaves an order or a wording to the model, accept every allowed outcome or leave it out of the assertion. When a scenario has to state one allowed choice to exercise it, mark it `@pytest.mark.choice("<clause and what it leaves open>")`. A red `choice` row is a question for the contract, not a defect.

Starting a delegation is the only step that is ever repeated: a front desk whose worker exits before it registers starts once more, and the timeline says so. Nothing after a scenario's first step is retried.

## Live conversation evaluations

Real models are an explicit additional run:

```sh
uv run --no-sync pytest tests/e2e/test_delegation_live_models.py --e2e --live-models
```

Configure the cloud project's `LIVEKIT_URL` and its `LIVEKIT_INFERENCE_API_KEY` and
`LIVEKIT_INFERENCE_API_SECRET` (or `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`). The selected
project must match the inference gateway. `E2E_FRONTEND_MODEL` and `E2E_ROUTING_MODEL` select
the two model IDs; both default to `google/gemma-4-31b-it`, using separate model instances.
There is no scripted fallback when a selected model or its credentials fail.

The journeys use a real frontend, a real routing model and independent stock A2A services.
They check date responses, side questions, new topics, ambiguity and grouped name collection
with full and partial answers. Each writes `live-model-report.json` beneath its pytest artifact
directory: model IDs, turn timings, perceived conversation, original communication events and
task/input state. Assertions check original-task routing and the person's exact forwarded words;
they allow the model to choose natural wording. Keep failed runs when evaluating model quality.
The voice case also needs `livekit-server` on PATH. It uses live frontend/routing models and
deterministic tone STT/TTS, with actual worker/job processes and audio through the isolated SFU.
Its `voice-observations.json` records the speech and audio received by the caller.
The final received utterance must confirm the booking and date, alongside a completed
original task and exactly one forwarded response; acknowledging the date alone is insufficient.

Response recognition also has a labeled corpus in `cases/input_routing.json`. Development
and held-out cases use an ordinary TextSession with a scripted frontend and the real
routing model. Each case explains its expected source selection; the test checks both the raw
model verdict and the native reservations, including the person's exact words. This separates
classification quality from the frontend's later tool choices.

```sh
uv run --no-sync pytest tests/e2e/test_routing_eval_live_models.py --e2e --live-models \
  -k development --basetemp /tmp/routing-development
uv run --no-sync pytest tests/e2e/test_routing_eval_live_models.py --e2e --live-models \
  -k heldout --basetemp /tmp/routing-heldout
uv run --no-sync python -m tests.e2e.framework.routing /tmp/routing-heldout
```

Tune against development cases, freeze the prompt, then evaluate the held-out cases. Keep
failures and labels unchanged after inspecting results. `E2E_ROUTING_PROMPT` optionally selects
a prompt file for experiments; the native tool schema, validation and storage path stay in use.
Reports retain the effective prompt and SHA-256, expected and observed selections, native input
state and latency. Summaries include failed cases and cases without a verdict in the total.
These are model-quality evaluations, not required correctness CI.

## Files

| File | Journey | Live or scripted |
| --- | --- | --- |
| `test_framework.py` | Conversation restart, received speech and interruption during actual audio playback | Scripted models and tone speech; real app processes, SQLite and isolated SFU |
| `test_tool_delivery.py` | Unawaited exact output crosses two A2A hops into received voice audio once; silent Working status and one original business effect/result | Scripted LLM/routing with explicit tone TTS; real app processes, SQLite, HTTP/SSE and isolated SFU |
| `test_delegation_voice.py` | `examples/delegation-voice` itself: progress, a question, read-back and the exact job ID heard once; small talk while a job works; ambiguous, partial and combined answers across concurrent tasks; corrections; a refused read-back; merged text messages; cancelling one task | The unmodified example under a provider mode (scripted models, tone speech); the configured project's rooms, endpoint routing and AgentDB |
| `test_delegation_call.py` | Delegation scenarios on a call, one linear test body each: what the person says, what each desk's tool does step by step, what the person hears and what each desk received; a failure prints the merged timeline (`framework/delegation/`, `apps/delegation_agent.py`) | Real front desk and desk processes, SQLite, A2A and isolated SFU audio; every model and desk tool step answered by the test's director with real latency, acting only on what each request shows |
| `test_delegation_text.py` | The same delegation scenarios over the front desk's text door, and a call and text on one thread: what the person reads from each streamed reply, what each desk received | As `test_delegation_call.py`; the person writes through the public `AgentClient` with a thread grant |
| `test_delegation_recovery.py` | Delegation through failure and recovery: a desk killed, paused or shut down mid-task, the front desk restarted, a call redialed, a model that names a bad task or calls the tool twice; `Delegation.skip` moves the host clock of every process at once to cross lease, queue and request timers | As `test_delegation_call.py`; a restarted process keeps its address and data, and a paused one is stopped with `SIGSTOP` |
| `test_stock_a2a.py` | Remote Message replies and input-required continuation after frontend restart | A stock A2A SDK server in a separate process; ordinary frontend, scripted model, real HTTP/SSE and SQLite |
| `test_adk.py` | The same RemoteAgent frontend runs an ADK agent and its tool | Pinned ADK and A2A SDK in a separate environment/process; scripted inference, real server and HTTP transport |
| `test_delegation_live_models.py` | Intent routing, grouped remote questions, partial responses and spoken continuation after a side question | Opt-in real frontend and routing models; stock A2A peer processes, real HTTP/SSE and isolated SFU audio |
| `test_delegation_getaway_live_models.py` | `examples/getaway` itself: a flight, a flight and a hotel, a change and a cancellation while a desk works, a side question, the same booking in text, and a question heard on the call answered in text; checks the bookings, charges and task states in the application's own store and that the person heard or read the booking | Opt-in: the unmodified example on LiveKit Inference with tone speech, its real desk processes, SQLite and isolated SFU audio; the person answers from one fixed facts table |
| `test_routing_eval_live_models.py` | Labeled response recognition, partial and grouped replies, refusals, side questions and ambiguity | Opt-in real routing model; scripted frontend through the production TextSession and native storage boundary |
| `test_worker.py` | Job processes: IPC launch, health kill, wire faults, stress; a real worker's crashed, leaking, slow-initializing and orphaned jobs and their logs; a process that dies holding a storage turn; worker processes serving their text doors | Hermetic: real OS processes, local SQLite (AgentDB case skips without a project) |
| `test_cli.py` | The CLI launcher: module launch, failure exits, one shutdown budget across drain and cleanup, signals while a real job process runs | Hermetic: real OS processes and signals |
| `test_preload.py` | Application preloads before readiness, spawn and forkserver, copy-on-write, unsafe preloads refused | Hermetic; forkserver cases run on Linux only |
| `test_text.py` | Text across two workers: shared history and idempotent replay, input required and approval answered on the other worker, a worker killed mid-turn; a dropped stream read back by `tasks/get` | Worker processes need live AgentDB; in-process servers run on SQLite (and AgentDB when configured) |
| `test_endpoints.py` | HTTP and WebSocket through the LiveKit node: streaming, drain, abnormal close, token forwarding; a console worker delegating to its own endpoint over loopback | Node journeys need a live project; the console journey is hermetic |
| `test_room.py` | Room waits settle on a real SFU disconnect; a later publication is seen | An isolated `livekit-server` (`sfu.py`) |
| `test_job_regressions.py` | Past worker bugs through real job processes: tool subprocesses, crashed entrypoints, child log levels, explicit credentials, dev vs production drain, failed spawns | Hermetic: real OS processes, local aiohttp stand-ins |
| `test_room_regressions.py` | Past room bugs: participant waits, concurrent connects, room deletion, agent leaving, dispatch metadata, background and initial speech, encrypted data, callback publication, native memory | An isolated `livekit-server` (`sfu.py`) |
| `test_v1_client_compat.py` | v1 clients (client-sdk-js, components-js/agents-ui, Swift, Android, Flutter, React Native, the starters, agents-playground, ESP32) finding, hearing, dispatching, calling and losing a 2.0 agent; the playground's `lk.agent.session` protocol; avatar workers | An isolated `livekit-server` (`sfu.py`); a real worker and job, scripted models (`v1_clients.py`) |
| `test_v1_client_compat_conversation.py` | The same v1 clients' chat, transcription streams, legacy packets, interruptions, expressions and pre-connect audio per SDK family | An isolated `livekit-server` (`sfu.py`); a real worker and job, scripted models (`v1_clients.py`) |
| `test_v1_client_compat_avatar.py` | Avatars: the person hears and sees the avatar speak a reply, a cut-in clears it, legacy packets name its microphone; a v1 avatar worker against a 2.0 agent and a 2.0 avatar worker against a v1 agent, both ways over the plain `lk.playback_finished` | An isolated `livekit-server` (`sfu.py`); a real job, the real `DataStreamAudioReceiver` and `AvatarRunner` with `FakeVideoGenerator`, v1 peers in `v1_clients.py` |
| `test_room_io_regressions.py` | Room text in and transcription out across sessions, encrypted microphone audio, an unanswered room deletion at shutdown; a Python stage over the avatar data-stream output (playback reports, clear, a late avatar) | An isolated `livekit-server` (`sfu.py`); the deletion case is hermetic |
| `test_audio_processors.py` | Python audio frame processors on room input: what the STT hears, track replacement, failures | An isolated `livekit-server` (`sfu.py`) |
| `test_noise_cancellation_compat.py` | Shipped noise cancellation models (NC, BVC, Krisp, ai-coustics) passed as `AudioInputOptions(noise_cancellation=...)` | An isolated `livekit-server`; the Cloud case needs a LiveKit Cloud project |
| `test_encryption.py` | End-to-end encrypted rooms: media and data between a job and a person | An isolated `livekit-server` (`sfu.py`) |
| `test_rpc_regressions.py` | RPC to a missing method under short deadlines | An isolated `livekit-server` (`sfu.py`) |
| `test_simulation_regressions.py` | A simulator interrupts a greeting in a simulated job | An isolated `livekit-server` (`sfu.py`), a real job process |

Only the models (`tests/fakes.py`) and the application service (`resources.RecordingService`)
are scripted; agent execution, tools, approval, leases, persistence and transports are the
production implementation.

The lean text storage journey runs against two loopback servers sharing SQLite, and against
AgentDB when configured. It checks `bind()` checkpoints and an unsaved control, reading
persisted conversation state through fresh requests on the other server. Application fields
still require `save_context`:

```sh
uv run --no-sync pytest tests/e2e/test_text.py --e2e -k text_session_storage
```

## Prerequisites

- ADK interoperability: install its pinned dependencies in an isolated environment and select
  that interpreter. CI prepares it automatically; locally:

  ```sh
  uv venv --python .venv/bin/python /tmp/agents-adk-peer
  uv pip install --python /tmp/agents-adk-peer/bin/python -r tests/e2e/adk.requirements.txt
  ADK_E2E_PYTHON=/tmp/agents-adk-peer/bin/python uv run --no-sync pytest tests/e2e/test_adk.py --e2e
  ```

- Live journeys: `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` naming a project with
  AgentDB. A missing variable fails the selected test instead of skipping it. Against a local
  development node, also set `LIVEKIT_WORKER_INSECURE=1` for `test_endpoints.py`.
- Room journeys: `livekit-server` on `PATH`; `sfu.py` runs its own on free ports with private
  keys, so a developer's server on :7880 is never touched.
- Noise cancellation: `livekit-plugins-noise-cancellation` and `livekit-plugins-ai-coustics` are
  dev dependencies; the LiveKit Cloud case skips without a project.

## Layout

- `conftest.py`: fixtures owning worker processes, threads, storages and job runners. Cleanup runs on failure and cancellation and reaps every child.
- `resources.py`: process, in-process server and recording-service ownership, and the bounds.
- `drivers.py`: A2A actions and wire observations; no verdicts.
- `sfu.py`: the isolated SFU fixture and the room helpers (tokens, connections and tones).
- `ready.py`: atomic process-readiness and receiver-observation files.
- `v1_clients.py`: the agent the v1 client compatibility journeys dispatch (tone STT and TTS),
  and the client moves they repeat, each as the v1 client does it on the wire.
- `processes.py`: process-tree evidence captured before cleanup, and the job-runner builders.
- `text_worker.py`, `job_worker.py`, `forkserver_freeze.py`: the applications the tests run as
  separate processes.
