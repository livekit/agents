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
logs or model text. There are no retries, except a delegation's start: a frontend whose
worker exits before it registers starts once more, and the timeline says so. Every action is
bounded.

The `e2e` fixture runs ordinary application modules from `apps/` and owns their processes,
text clients and RTC callers. Correctness apps use scripted models and deterministic speech;
application logic, native execution, storage and transports remain real. Restart preserves
the app's data directory and creates a fresh process. The fixture also owns the test's
`timeline`: an actor adds its events with `e2e.timeline.add(actor, text)` and reports that it
cannot go on with `fail(actor, reason)`, and `await e2e.timeline.bounded(work, what)` waits at
most 20 s and ends at once on such a failure. A failed test prints its timeline.

```python
async def test_a_spoken_reply(e2e):
    app = await e2e.start_app("tests.e2e.apps.voice_conversation", voice=True)
    async with e2e.voice_client(app) as caller:
        await caller.say("what time is it")
        assert await caller.hear() == "it is noon"
        assert caller.heard[-1].audio_seconds > 0
```

The caller (`framework/voice.py`) says words and returns once they played, and hears with
`hear()` (the next utterance's text, once its audio arrived), `hearing(within=)` (the next
utterance as it starts; `heard(words)` reads on), `hears_nothing(seconds)`, `speaking(text)`
and `talked_over()`. Each step is bounded on the timeline. `caller.heard` records every
utterance the caller received, in order, as `ReceivedSpeech` (text, audio seconds, segment ID,
and when its first audio frame arrived and its step ended), including one cut short, as far as
it was read; the transcript does not say whether it was cut. `e2e.chat_client(app, endpoint)`
is the person writing to a text door (`framework/text.py`): `send`, `read` and the `updates`
record. A feature passes `client=` to either entry to make its own subclass, as delegation does.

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
`framework/script.py` is the script service an app's scripted models, tones and host clock ask
in the test process, and `framework/scripted.py` is its app side (`ScriptedLLM`,
`ScriptedPhrases`, `follow_clock`), which reads the service's URL from `E2E_SCRIPT`. A plain
`Script` says the reply the test gave to the person's words (`script.replies`), as
`apps/scripted_conversation.py` runs it. A suite subclasses `Script` for its own policy and
routes, as `delegation/director.py` does, and an app overrides `ScriptedLLM.scripted()` to turn
what the service is shown and replies into its own tools, as `delegation/agent.py` does.
See the [framework design](../../docs/proposals/e2e.md) for provider and acceptance policies.

An app's model is scripted in one of two ways:

| | `FakeLLM` (`tests/fakes.py`) | `ScriptedLLM` (`framework/scripted.py`) |
| --- | --- | --- |
| Where the replies are written | In the app's code | In the test: a suite's default rules, or one reply in the scenario |
| When a reply is decided | Before the app starts | At each request, while the test runs |
| What the test sees of the model | Nothing | Every request the model received |
| Use it when | The reply is known before the run and the test is about something else: a room, a worker, auth, a restart, another A2A server | The reply depends on the run (a task's ID, the second time the person says the same words), the test scripts or checks one model turn, or many tests share one app |

`start_app(module, project=True)` runs the app against the configured project (`LIVEKIT_URL`,
key and secret) instead of the isolated SFU: its rooms, Cloud endpoint routing and AgentDB. A
voice job that delegates to its own endpoints needs it only to reach them through Cloud's
routing, and a call's dispatch carries its thread with `voice_client(app, thread_id=...)`.

The deterministic exact-output journey uses an explicit `ToneTTS` leg to own the requested
words. Realtime sessions require an explicit TTS leg or registered custom TTS node for
`ctx.say`; a generative realtime request cannot promise exact words. Ordinary `session.say`
keeps its separate realtime convenience behavior. The correctness journey runs without
`--live-models`; real-model conversational acceptance remains an additional run.

## Delegation scenarios

The delegation suite, its harness and the agent program it starts are in [`delegation/`](delegation/README.md), which says how to run, read and write a scenario.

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
What the routing model does with a call to a remote agent has its own corpus,
`cases/call_routing.json`: each case gives the remote agent's tasks, the person's words, the
call the scripted frontend makes and the expected verdict. Run
`test_call_routing_eval_live_models.py` the same way and summarize it with `--verdicts`; the
summary counts a wrong skip and a wrong new alone, since they drop or duplicate work.
These are model-quality evaluations, not required correctness CI.

## Files

| File | Journey | Live or scripted |
| --- | --- | --- |
| `test_framework.py` | Conversation restart, a model the test scripts, received speech and interruption during actual audio playback | Scripted models and tone speech; real app processes, SQLite and isolated SFU |
| `test_tool_delivery.py` | Unawaited exact output crosses two A2A hops into received voice audio once; silent Working status and one original business effect/result | Scripted LLM/routing with explicit tone TTS; real app processes, SQLite, HTTP/SSE and isolated SFU |
| `delegation/test_call.py` | Delegation scenarios on a call, one linear test body each: what the person says, what each backend's tool does step by step, what the person hears and what each backend received; a failure prints the merged timeline (`delegation/`) | Real frontend and backend processes, SQLite, A2A and isolated SFU audio; every model and backend tool step answered by the test's director with real latency, acting only on what each request shows |
| `delegation/test_text.py` | The same delegation scenarios over the frontend's text door, and a call and text on one thread: what the person reads from each streamed reply, what each backend received | As `delegation/test_call.py`; the person writes through the public `AgentClient` with a thread grant |
| `delegation/test_recovery.py` | Delegation through failure and recovery: a backend killed, paused or shut down mid-task, the frontend restarted, a call redialed, a model that names a bad task or calls the tool twice, an action's read-back answered with a yes, a no or a side question, or followed by changed arguments; `Delegation.skip` moves the host clock of every process at once to cross lease, queue and request timers | As `delegation/test_call.py`; a restarted process keeps its address and data, and a paused one is stopped with `SIGSTOP` |
| `delegation/test_cloud.py` | A delegation on LiveKit Cloud: a call's frontend delegates to a backend in its own worker; the caller hears the backend's result once, and the backend's task is completed in AgentDB | As `delegation/test_call.py`, on the configured project's rooms, endpoint routing and AgentDB; skips without the project's variables |
| `test_stock_a2a.py` | Remote Message replies and input-required continuation after frontend restart | A stock A2A SDK server in a separate process; ordinary frontend, scripted model, real HTTP/SSE and SQLite |
| `test_adk.py` | The same RemoteAgent frontend runs an ADK agent and its tool | Pinned ADK and A2A SDK in a separate environment/process; scripted inference, real server and HTTP transport |
| `test_delegation_live_models.py` | Intent routing, grouped remote questions, partial responses and spoken continuation after a side question | Opt-in real frontend and routing models; stock A2A peer processes, real HTTP/SSE and isolated SFU audio |
| `test_routing_eval_live_models.py` | Labeled response recognition, partial and grouped replies, refusals, side questions and ambiguity | Opt-in real routing model; scripted frontend through the production TextSession and native storage boundary |
| `test_call_routing_eval_live_models.py` | Labeled calls to a remote agent with open tasks: new work, a change, a repeat, a status question, an answer | Opt-in real routing model; scripted frontend on a VoiceSession and a scripted A2A peer |
| `test_worker.py` | Job processes: IPC launch, health kill, wire faults, stress; a real worker's crashed, leaking, slow-initializing and orphaned jobs and their logs; a process that dies holding a storage turn; worker processes serving their text doors | Hermetic: real OS processes, local SQLite (AgentDB case skips without a project) |
| `test_cli.py` | The CLI launcher: module launch, failure exits, one shutdown budget across drain and cleanup, signals while a real job process runs | Hermetic: real OS processes and signals |
| `test_preload.py` | Application preloads before readiness, spawn and forkserver, copy-on-write, unsafe preloads refused | Hermetic; forkserver cases run on Linux only |
| `test_text.py` | Text across two workers: shared history and idempotent replay, input required and approval answered on the other worker, a worker killed mid-turn; a dropped stream read back by `tasks/get` | Worker processes need live AgentDB; in-process servers run on SQLite (and AgentDB when configured) |
| `test_endpoints.py` | HTTP and WebSocket routing, streaming, drain, abnormal close, token forwarding and grant enforcement | The configured LiveKit Cloud project for all registered-worker cases and loopback for the console journey |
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
  AgentDB. A missing variable fails the selected test, except a Cloud case whose row above says
  it skips, such as the delegation cloud scenario. Run the full endpoint suite against Cloud with
  `uv run --no-sync pytest tests/e2e/test_endpoints.py --e2e`. Public route tests identify the
  project with a token that has no endpoint call grant. To use a local development node
  instead, point all three variables at that node and set `LIVEKIT_WORKER_INSECURE=1` for its
  self-signed WebTransport identity.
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
