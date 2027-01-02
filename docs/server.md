# AgentServer and entrypoints

> **Task design under review.** Task identity, hybrid replies and ownership changes here
> describe [the proposed API](proposals/a2a-tasks.md). The current runtime still creates tasks
> before handlers run and exports `AsyncToolset`. Implementation awaits docs approval.

`AgentServer` serves application entrypoints. Modules can declare doors on
an `AgentHandler` and the server assembles them. Text endpoints receive A2A
requests; voice entrypoints attach a `VoiceSession` to a room. Both receive
runtime thread/storage access, while application context loading and saving
remain explicit.

Voice entrypoints accept `on_session_end`, called with the `JobContext` once
the job's session has ended, and `on_simulation_end`, called with a `SimulationContext`
after a simulated conversation finishes. It exposes the simulator verdict and
lets application checks veto the result. See [testing and simulations](testing.md#simulations)
for registration, context fields and verdict semantics.

## Text entrypoints

```python
from livekit.agents import AgentServer, RunResult
from livekit.agents.a2a import A2ASessionContext
from livekit.agents.storage import AgentDBStorage

server = AgentServer(storage=AgentDBStorage(), agent_name="scheduling")

@server.a2a_session(endpoint="scheduling", description="Book, confirm or move an appointment.")
async def text(ctx: A2ASessionContext) -> RunResult[Appointment]:
    app = SchedulingContext(clinic=clinic_service)
    await ctx.store.load_context(app)
    result = await scheduler.run(
        ctx.message, message_history=ctx.message_history, context=app
    )
    await ctx.store.save_context(app)
    return result
```

Return the full `RunResult` so native input/approval continuations survive. In the proposed
hybrid mapping, `status="input_required"` creates or suspends one task. A normal completed
result becomes a Message when no task exists, or the task's final artifact when it owns the
work. A no-output turn does not manufacture a business task. Explicit handler transitions
can request task semantics; see [handler outcomes](#handler-outcomes). Save application
fields explicitly before returning either result.

Called once per turn with the agent's partition already loaded; a batched burst
is one call. The return value is the answer, or the handler is an async generator
that streams it (below); the framework commits the partition and delivers it. A handler
that raises fails its existing task; a taskless failure is a request error, not a fabricated task.
The exception is logged, and the caller reads "An internal error occurred". To give the caller a
reason, return `Failed(error)` or raise `ToolError(message)`; a generator can only raise.

The following existing streaming handler uses task artifact chunks. Under hybrid A2A it
requires task ownership before forwarding chunks, or buffers text into a final Message.
Do not emit task events without a task ID. Exact pre-promotion streaming API is a review gate.
A handler that streams its answer is an async generator (`AsyncIterator[str]`):

```python
@server.a2a_session(endpoint="travel-desk", description="Plans trips.")
async def chat(ctx: A2ASessionContext) -> AsyncIterator[str]:
    trip = Trip(airline=AirlineClient())
    await ctx.store.load_context(trip)
    async with travel_desk_agent.run_stream(
        ctx.message, context=trip, message_history=ctx.message_history,
    ) as s:
        async for delta in s.stream_text(delta=True):
            yield delta
    await ctx.store.save_context(trip)
```

- Each yielded `str` is delivered as `ctx.stream(...)` delivers it; a non-`str` fails the
  task with a `TypeError`.
- The outcome is the `RunResult` of the last `run_stream` the handler opened for this
  request (completed with its typed output, or input-required); it finalizes the streamed
  answer without sending the text again. A run that fails raises in the handler.
- A generator that opened no `run_stream` completes with the joined yielded text.

`ctx.stream(source)` is the lower-level form: forward the run's text through it and return
`await s.result()`. See [managed streaming endpoints](agents.md#managed-endpoints-and-persistence)
for the persistence and cancellation contract.

A handler using `await agent.run(...)` can use automatic managed forwarding.
`run_stream(...)` instead gives its consumer control of delivery, so the same
text occurrences are not forwarded by both paths.

A module defines its doors on an `AgentHandler` and leaves the server to
the entrypoint, which serves them with `server.add(handler, ...)`:

```python
back_office = AgentHandler()

@back_office.a2a_session(
    endpoint="backend", description="The back office.", partition_key="backend"
)
async def text(ctx: A2ASessionContext) -> str: ...
```

Each text or voice entry point selects its own `partition_key`, defaulting to
`"default"`. Matching keys in the same thread share history and write ownership;
different keys keep independent conversations. A handler is only a grouping of
entry points and can contain both text and voice. `livekit.agents.a2a_session` and
`rtc_session` are the same decorators for a single door with no handler;
`server.a2a_session` and `server.rtc_session` serve one in one step.

The handler explicitly calls an agent or a [TextSession](text-session.md).
A direct `agent.run()` executes that agent. To continue a conversation, load application
context and pass `context=ctx.store.bind(app)` to the agent or text session. The binding
checkpoints shared conversation state; save application fields explicitly.

| `A2ASessionContext` | What                                                                                                                 |
| ------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `message`           | the turn's user message, a `ChatMessage`: every part of every message in the batch, in order; `message.text_content` |
| `messages`          | the individual A2A messages of the batch, each a [`Message`](clients.md#a-client-for-an-endpoint) record: `message_id`, `parts`, `metadata`, `channel`, `received_at`, `.text`, `.data` |
| `message_history`   | the agent's history so far                                                                                           |
| `store`             | managed storage for explicit application-context load/save |
| `thread`           | the durable thread; see [threads.md](threads.md)                                                                  |
| `task_id`           | optional: the tracked work this turn answers; absent for taskless conversation                                                                                       |
| `tasks`             | the partition's recent tasks                                                                                              |
| `caller_history`    | a delegating caller's conversation, when it sent one; see [multi-agent composition](agents.md#working-with-other-agents)                           |
| `update(text)`      | a progress message to the client while the turn runs                                                                 |
| `stream(source)`    | forward text chunks from an async iterable as they arrive; returns the joined text                                   |

### Progress, checkpoints and cancellation

`A2ASessionContext.update()` and `stream()` are handler coroutines and must be awaited.
A tool's `RunContext.update()` and `say()` have a different
[immediate-admission contract](delegation.md#progress-and-exact-output): their admitted work
remains owned when the optional reader is discarded, and final output waits for prior
admitted exact delivery.

The handler runs as one call the turn awaits. What it reports, `update(text)`,
the text `stream(...)` and managed forwarding send, and each checkpoint a run
reaches, crosses to the turn in the order the handler awaited it:

- **Ordering.** Reports reach the client in that order, and all reports awaited
  before the handler returned are delivered before its answer.
- **Backpressure.** At most 64 reports wait unread. Past that, `update()` and token
  forwarding wait until the turn reads, so a handler never runs ahead of its turn.
- **Checkpoints.** A run's checkpoint (before a model request or a result delivery,
  and `stream()` before its first chunk) waits for the turn's verdict. It yields once
  the client cancels the task; the run then stops and the task ends `canceled`.
- **Cancellation.** A turn that loses its lease or fails a step cancels the handler.
  The handler sees `CancelledError` where it waits. Its cleanup (`finally`, `async with`)
  completes before the turn closes, up to the host teardown limit. A cancelled
  handler commits nothing.
- **A departed client.** A client that disconnects or stops reading does not stop the
  turn. The handler keeps running, its reports are dropped from that client's stream
  (`update()` texts still reach the journal), and the answer is committed and
  available to `tasks/get` for real tasks, or retry recovery through the saved request
  receipt for Message replies. Exact tool output still needs a live boundary to accept it;
  a missing observer can fail its delivery waiter without canceling the business task.
- **After the answer.** Current handler reports cannot outlive their output boundary.
  The proposed durable task runner owns later work independently and records progress/results
  for future observation. Returning `Working` alone does not schedule that runner or persist
  an arbitrary Python continuation. See [durability](proposals/a2a-tasks.md#durability-and-deployment).

| Decorator parameter                 | What                                                                                                                                     |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `endpoint`                          | the last path segment of the endpoint's URL                                                                                              |
| `description`                       | required: what another agent reads to decide whether to call                                                                             |
| `inbox`, `debounce`, `wait_timeout` | see below                                                                                                                                |
| `storage`                           | this endpoint's storage when it is not the server's                                                                                      |
| `version`                           | the card's version                                                                                                                       |

The decorator returns an `A2AEndpoint`: its `name`, its `url` once the server knows its
project and deployment, and `card()`, the agent card as JSON. Pass it wherever a delegate
or a client wants the endpoint.

### What a text door exposes

Each `a2a_session` is a public HTTP endpoint at
`/agents/<agent>/<deployment>/<endpoint>` ([where it is served](#launching-and-shutdown)).
It serves only:

| Request | Exposes |
| --- | --- |
| `GET .well-known/agent-card.json` | Agent name, description, version and URL |
| `POST v1` | A2A message and task methods defined by the [protocol](protocol/a2a.md#tasks) |

[Endpoint authentication](auth.md#endpoints) defines the permissions for these
requests. History, partitions, context and the journal are not content routes
of an A2A door; use the [thread APIs](clients.md#reading-a-thread). Under
`lk agent console` the local listener is unauthenticated.

`AgentServer(preload_modules=[...])` imports preload modules in the supplied
order before job readiness. Import failures stop initialization and identify
the module; see [Python preloading](internals/processes.md#python-preloading).

The Python entrypoint runs the server with `cli.run_app(server)`. The shared
`lk-agents-cli` crate parses `start` and `console`; the Go `lk agent` command
owns development reloads, console interaction, and terminal presentation:

```python
from livekit.agents import AgentServer, cli

server = AgentServer(storage=AgentDBStorage())
server.add(front_desk, back_office)

if __name__ == "__main__":
    cli.run_app(server)
```

| `AgentServer` option | What |
| --- | --- |
| `storage` | where threads live; default the local `SQLiteStorage()`, so a server always has storage |
| `agent_name`, `preload_modules` | see above and below |
| `ws_url`, `api_key`, `api_secret` | the LiveKit project; default `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` |
| `num_idle_processes` | job processes kept warm ahead of dispatch; `min(ceil(cpus), 4)` in production, none in development |
| `load_threshold` | load at which the worker stops taking jobs; production default 0.7 |
| `job_memory_warn_mb`, `job_memory_limit_mb` | a job process's memory warning and kill thresholds in MB; default 1000 and none |
| `drain_timeout` | maximum seconds to wait for active work after stopping admission; default 3600; zero skips waiting |
| `shutdown_timeout` | total process shutdown budget in seconds, including draining and cleanup; default 3610; must exceed `drain_timeout` |
| `reconnect_grace` | seconds a registered worker may stay disconnected from LiveKit before `/` fails; default 30; see [Health and metrics](#health-and-metrics) |
| `stuck_timeout` | seconds the host may leave the worker's heartbeat unanswered before `/` fails; default 5 |
| `listeners` | the worker's `public`, `health` and `prometheus` listeners; see [Listeners](#listeners) |

Every option but `storage` and `preload_modules` is a key of
`ServerOptionsKwargs`, declared once with the server's defaults; a type checker flags an
unknown one. Process tuning (connection retries, the job processes' start method, executor,
timeouts and HTTP proxy) is not an `AgentServer` option: the launcher sets it (see
[Launching and shutdown](#launching-and-shutdown)).

## Worker load and admission

The default load signal is CPU utilization normalized to effective CPU capacity, averaged
by elapsed time over 2.5 seconds. CPU counters refresh at most once per 500 ms, including
during dispatch bursts. Linux accounting uses the process's cgroup, visible ancestor quotas
and CPU sets, preserving fractional CPU limits in both cgroup versions. `NUM_CPUS` explicitly
overrides detected capacity.

Admission reserves at least 0.175 normalized CPU load for each pending job, increasing the estimate when
observed per-job utilization is higher. A launched job retains an additional minimum startup reservation
for five seconds, covering the CPU measurement window. This temporarily counts some
measured startup CPU twice to protect existing sessions while the new load settles. Prewarming controls process readiness;
it does not set admission capacity. The per-job estimate is internal and does not establish
a concurrent-session limit.

A worker stops admitting jobs at `load_threshold` and resumes below 90% of that threshold
(0.63 with the default). Status reports and individual job offers use the same hysteresis.
Admission waits for the first valid CPU measurement and stops if measurements are five
seconds old. Invalid custom load values do not refresh that deadline; a custom load callback
has a five-second timeout. Offers waiting for measurements expire within five seconds.
Draining always stops admission, including when capacity limits are disabled.

CPU utilization does not establish memory or latency capacity. Qualify the worker and its
`load_threshold` under representative sustained load and dispatch bursts, observing session
latency and memory as well as CPU. Scale out below the admission threshold so new workers
become ready before existing workers fill up.

## Listeners

A worker has three listeners, each with its own host and port: public traffic never shares
a port with operational information.

```python
server = AgentServer(
    listeners={
        "public": {"host": "127.0.0.1", "port": 8080, "proxy_headers": True},
        "health": {"host": "0.0.0.0", "port": 8081},
        "prometheus": {"host": "0.0.0.0", "port": 9090},
    }
)
```

| Listener | Serves | Opens | Default |
| --- | --- | --- | --- |
| `public` | agent endpoints and [HTTP routes](#http-routes) | when the worker serves its own endpoints: registered with a self-hosted LiveKit server, or under `lk agent console`; on LiveKit Cloud, Cloud routes them | `0.0.0.0:8080` |
| `health` | `/`, `/ready` and `/worker` | always | `0.0.0.0:8081` |
| `prometheus` | `/metrics` | when given | off |

Each listener takes `host` and `port`; `public` also takes `proxy_headers`. A key or a whole
listener left out keeps its default; a type checker flags an unknown listener or key, and the
server ignores it. In development and the console, every listener binds `127.0.0.1` on a free
port. The worker logs every listener at startup, including the ones that are off, with its
address or the reason it is off.

`proxy_headers` (default `False`) reads the client address and scheme from
`X-Forwarded-For` and `X-Forwarded-Proto`. Enable it only when every request reaches the
worker through a proxy that sets these headers; otherwise a client can choose the address
and scheme it is seen with.

The health and metrics listeners are unauthenticated and report the SDK version, load and
running jobs. Kubernetes probes and Prometheus reach them by pod IP: never expose them
through a Service or Ingress, and restrict them with a NetworkPolicy where the cluster
supports one.

### Health and metrics

`/` answers whether the worker is up, for startup and liveness probes; `/ready` whether it
should receive traffic, for readiness probes. A failure is `503` with the state as its body:

| State | `/` | `/ready` |
| --- | --- | --- |
| starting: not registered yet, or the job process pool has not filled for the first time | `503 starting` | `503 starting` |
| ready: registered, and the pool has warmed its idle processes once | `200 OK` | `200 OK` |
| reconnecting after a dropped connection | `200 OK` | `503 reconnecting` |
| disconnected: reconnecting for longer than `reconnect_grace` (30 s) | `503 disconnected` | `503 disconnected` |
| draining | `200 OK` | `503 draining` |
| failed: reconnection gave up, or the pool cannot start | `503 failed` | `503 failed` |
| stuck: the host's event loop has not responded for `stuck_timeout` (5 s) | `503 stuck` | `503 stuck` |

The pool counts once: later refills after dispatches leave readiness unchanged, and with no
idle processes (development) a started pool is enough. Load does not change readiness; a
full worker reports it to LiveKit through its status, and dispatch avoids it. `/` fails only
on a failure a restart can fix, never on a drain or a short reconnect, so a brief LiveKit
outage never restarts workers. The host refreshes a heartbeat every 500 ms and the probes
read it without waiting on the host. `/ready` fails as soon as draining starts, so the pod
leaves rotation before it stops; set `terminationGracePeriodSeconds` above
`shutdown_timeout`.

```yaml
ports:
  - { name: health, containerPort: 8081 }
startupProbe:   { httpGet: { path: /, port: health }, periodSeconds: 1, failureThreshold: 300 }
livenessProbe:  { httpGet: { path: /, port: health }, periodSeconds: 1, failureThreshold: 5 }
readinessProbe: { httpGet: { path: /ready, port: health } }
```

LiveKit Cloud runs the startup and liveness probes above and routes dispatch through
registration, so it sets no readiness probe.

`/worker` uses the protocol's generated protobuf JSON serialization: camelCase keys and
omitted default values. These operational
endpoints accept `GET` and `HEAD`; other methods receive `405` with an `Allow` header.

`/metrics`, on the `prometheus` listener, serves the worker's own state in the Prometheus
text format, for autoscaling and alerting:

| Metric | Type | Value |
| --- | --- | --- |
| `lk_agents_worker_load_ratio` | gauge | the load the worker admits jobs by, 0 to 1 |
| `lk_agents_worker_jobs` | gauge | jobs running |
| `lk_agents_worker_idle_processes` | gauge | warm processes ready for a job |
| `lk_agents_worker_idle_processes_target` | gauge | warm processes the pool keeps ready |
| `lk_agents_worker_process_ready_duration_seconds` | histogram | each job process's time from its spawn to ready: imports, `setup_fnc` and prewarm |

What a session measures (latency, usage, tools) is exported over OpenTelemetry; see
[Telemetry](telemetry.md).
`HEAD` reports the corresponding `GET` content length without sending its body.

The health and metrics listeners each admit at most 64 connections, accepts request heads up to 16 KiB and
64 headers, and serves one request per connection. Request headers must arrive within
5 seconds; the whole exchange, including probe callbacks and response writes, has a
10-second deadline. Requests with bodies, transfer encoding, invalid hosts or ambiguous
framing are rejected before host callbacks run. Shutdown cancels and joins active
connections. HTTP parsing, response headers and framing are handled by Hyper.

## Launching and shutdown

```bash
python main.py start --shutdown-timeout 55 --drain-timeout 45
python -m livekit.agents start main.py --shutdown-timeout 55 --drain-timeout 45
```

Both forms execute the entrypoint's `if __name__ == "__main__"` block, which calls
`cli.run_app(server)`. The module form is a Python-only adapter: it forwards the
command arguments and makes sibling imports available as a direct script launch
would. It does not search the module's globals for a server. The Go CLI can use
either form without changing the shared Rust CLI.

`start` accepts `--url`, `--api-key`,
`--api-secret`, `--log-level`, `--dev`, `--simulation`, `--cli-addr` (only with `--dev`),
`--shutdown-timeout`, and `--drain-timeout`. CLI timeout values override server
configuration. The process tuning flags are `--max-retry`, `--http-proxy`,
`--job-executor-type` (`process`, `thread`), `--multiprocessing-context` (`spawn`,
`forkserver`), `--initialize-process-timeout`, `--shutdown-process-timeout` and
`--session-end-timeout`.

`console` requires `--connect-addr`. By default it starts a simulated voice job and
accepts `--record`. To connect to a local A2A handler, pass `--endpoint <name>`.
The endpoint name must match a handler on the server. You cannot combine
`--endpoint` with `--record`.

Both commands operate on the server supplied to `cli.run_app(server)`. Help and invalid
arguments are handled before starting that server. The launcher has no `download-files` command.

The process emits JSON logs in every mode. The Go CLI owns colors and layout.
For compatibility with existing Go launchers, `--reload-addr` aliases
`--cli-addr`, and the hidden `--log-format` option is accepted without changing
JSON output. Neither option adds another rendering or execution path.

On SIGTERM, SIGINT, or SIGHUP, the native signal listener starts one monotonic
shutdown deadline and notifies the host. The host stops accepting work through the
worker's drain operation, waits for active work, closes remaining resources, and
finalizes its event loop. The drain phase reserves
`shutdown_timeout - drain_timeout` seconds for closure and cleanup. Time spent
waiting for the host to respond consumes that same budget. Early drain completion
makes its unused time available for cleanup. Repeated SIGTERM never restarts the
deadline; repeated Ctrl+C also keeps the original deadline.

The CLI owns process signal handling for its lifetime; applications must not replace
these handlers. Only one launcher can listen at a time. Registration failures abort
startup before the worker accepts work. A worker with agent endpoints or HTTP routes
registers over WebTransport (QUIC over UDP): when the server never answers the handshake, a
server without WebTransport (LiveKit Cloud production today) or a network that drops UDP,
startup fails after the connection timeout and says so. Every other failed connection attempt
is logged with its error and the next retry. The native listener starts the deadline
even when the host event loop is blocked before receiving the shutdown notification.

A native deadline remains responsive while host tasks, callbacks, executor
threads, or log output are blocked. If the deadline expires, the process exits
nonzero. Successful cleanup disarms it only after the host loop closes. It does
not reset or add a new cleanup timeout after draining.

Configure the application budget below the deployment's termination grace period,
leaving room for any `preStop` hook and an operational margin. A signal carries
no Kubernetes grace-period value; the framework does not query Kubernetes or
assume its default. Forced termination can still preempt application cleanup.

Signal capture, parsing, normalized log records, the remote CLI connection, and
deadline enforcement are shared host-neutral Rust services. Each language host supplies its already
constructed server; the shared Rust CLI never searches for or imports application modules.
Python logging conversion and asyncio ownership remain in the Python adapter.

The agent is named once, `AgentServer(agent_name=)`: the first segment of every door's address,
`/agents/{agent_name}/{deployment}/{endpoint}`. `LIVEKIT_AGENT_NAME` is the
default and `LIVEKIT_AGENT_NAME_OVERRIDE` a launcher's force. The voice door,
`@server.rtc_session(endpoint=)`, is named the same way, the agent's name when
left empty. Each text or voice door selects its saved history and state with
`partition_key=`, which defaults to `"default"` independently of these names.

The endpoint is served at `/agents/<agent>/<deployment>/<endpoint>`, with
`_` as the deployment of a worker registered without one. Where it is served
follows the server the worker registers with: LiveKit Cloud when the worker is hosted there
or its URL is a Cloud project's, decided before the job processes start so they delegate
alike. The registration's edition is checked against it, and a mismatch is logged:

| Worker | Served by | Authentication |
| --- | --- | --- |
| registered with LiveKit Cloud | Cloud, at `https://<project>.livekit.cloud/agents/...` | Cloud verifies the bearer token |
| registered with a self-hosted LiveKit server | the server, or the worker's public listener | the server verifies the bearer token; reached directly, the worker reads it unverified and warns that it runs in insecure mode |
| `lk agent console` (not registered) | the worker's public listener on `127.0.0.1` only | **none**: every caller holds every thread permission, new threads in the `console` scope; the worker logs that its endpoints are unauthenticated |

Every
endpoint publishes an agent card at `.well-known/agent-card.json`, so a
stock A2A client works with no LiveKit code: it sends a first message, gets
a `contextId` back, and sends it from then on. The card declares a bearer
scheme for a LiveKit project token or thread grant, always listed and
required.

The worker serves each text door itself, on the same exchange server as the HTTP routes
below; no application code runs before the handler. A door answers `GET`
`/<endpoint>/.well-known/agent-card.json` with its card and `POST` `/<endpoint>/v1` with
one JSON-RPC call; another path is `404`, another method `405`. Before either it
authenticates the caller, in this order:

1. the console's listener (`lk agent console`) vouches for every caller;
2. otherwise the worker reads the claims of the token the node verified, from
   `Authorization: Bearer`, else the `access_token` query parameter, and never verifies a
   signature itself; with no token, a request a node authorized is the project.

See [auth.md](auth.md#verification).

A refusal is `401` or `403` with a JSON `{"error": message}` body, the same for the card.
The body is read up to the 16 MiB payload budget; past it the call is refused with
JSON-RPC `-32602` before any turn. A streaming method answers `text/event-stream` with
`Cache-Control: no-cache`, one event per frame; every other answer, and an error, is one
`application/json` body. An `A2A-Extensions` request naming the LiveKit extension is echoed
back. The request's `A2A-Version` and `traceparent` reach the door, so the turn continues
the caller's trace. Limits, deadlines, drain and stop are the exchange server's (below): a
failure after an SSE stream started ends it with `x-lk-completion` trailers.

The endpoint serves the conversation and nothing else. A thread's history
and tasks are read from outside through the platform's threads service;
see [clients.md](clients.md). On a server with local `SQLiteStorage`, the worker
serves that threads service itself in development, and on the port
`LIVEKIT_THREAD_API_PORT` names otherwise.

## HTTP routes

`server.http` is a Starlette application for the application's own routes, served
alongside the agent's text doors, such as a token endpoint for a web client:

```python
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

@server.http.get("/token")
async def token(request: Request) -> Response:
    return JSONResponse({"token": await mint_browser_token(request)})
```

`get`, `post`, `put`, `patch`, `delete`, `route(path, methods=)` and `websocket`
register Starlette handlers. Each takes
`public=True` to serve the route without a LiveKit token; otherwise only a caller holding
the project's endpoint grant reaches it. Routes are served
at `/agents/{agent_name}/{deployment}/{path}`, where the worker's endpoints are
(see [Launching and shutdown](#launching-and-shutdown)); a handler reads the request's LiveKit
preamble as `request.state.lk_request`. Read the client host, without a port, from
`request.state.lk_request.client_addr`. The ASGI `client` value is `None`: through
Cloud, the worker does not know the original client socket address.

On Cloud, the worker registers the route manifest and Cloud delivers each incoming
request as metadata and a bidirectional byte stream after the node preamble. The public
listener produces the same metadata and stream for each connection it accepts, so
routes and endpoints run unchanged on either path.

The worker serves every exchange itself, so each language binding gets the same robust
server: it parses the request head and body (strict framing: no request smuggling through
both `content-length` and `transfer-encoding`), caps concurrent connections, bounds the head
and chunk metadata, times out a peer that stalls its body or stops reading, applies the
node's response-head deadline, frames the response, reports a failure after the response
head in `x-lk-completion` trailers, and treats a body the node reports cut short as a
disconnect. For a WebSocket upgrade it answers the handshake, frames messages with size
limits and a bounded inbox, answers pings and pings a quiet peer, and runs the close
handshake.

Drain admits no new exchange (a node retries a refused stream on another worker), closes
every open WebSocket with `1001` and lets the HTTP exchanges in flight finish beside the
jobs. Stopping cancels what still runs: a started response ends with an `x-lk-completion:
canceled` trailer, a WebSocket closes with `1001`.

The binding only adapts each parsed exchange to its own framework. It receives an
`HttpExchange`: the request head, then `receive()` for request events (body pieces,
WebSocket messages, disconnects) and `send()` for response messages (start, body,
WebSocket accept, messages and close). Python maps the exchange to one ASGI call, so routes
are Starlette or FastAPI applications; another binding maps the same exchange to its own
idiom.

The server is in [`lk-agents-worker/src/http/`](../rust/crates/lk-agents-worker/src/http/mod.rs),
with its binding contract in [`lk-agents-abi/src/worker/http/mod.rs`](../rust/crates/lk-agents-abi/src/worker/http/mod.rs).
A route of kind `text` goes to its A2A door
([`lk-agents-runtime/src/a2a/door/serve.rs`](../rust/crates/lk-agents-runtime/src/a2a/door/serve.rs))
instead of the binding.
Python route authoring and the ASGI adapter are in
[`livekit/agents/http/server.py`](../python/livekit-agents/livekit/agents/http/server.py):
`AgentRoutes` defines the routes and runs the application once per exchange.

## Voice entrypoints

```python
@server.rtc_session()
async def phone(ctx: JobContext) -> None:
    app = SchedulingContext(clinic=clinic_service)
    session = VoiceSession(
        llm=REALTIME_MODEL, context=app, thread=ctx.thread
    )
    await session.start(agent=scheduler, room=ctx.room)
    await session.store.load_context(app)
    await session.generate_reply(instructions="Greet the caller and offer help.")
```

The runtime resolves the dispatched thread before the handler runs. The
application constructs the frontend context and starts its voice session.
Speech, turn detection, agent replacement, and frontend event delivery follow
the [VoiceSession contract](voice-session.md).

## Handler outcomes

Tool and handler transitions have distinct meanings. An ordinary tool's
`Completed(value)` supplies that tool's result to the model. A handler can
use transport transitions to answer its A2A task.

```python
from livekit.agents import Completed, Failed, Rejected, InputRequired, Working

Completed(value)                 # tool result, or a completed transport task
Failed(error)                    # failed: the error text is the last message
Rejected(reason)                 # will not run this input
InputRequired(question)          # waiting on the person; asked in the facing agent's words
Working(message=None)            # transport working status; no Python checkpoint
```

When returned as handler transitions, these request task semantics: create tracked work if
absent, otherwise transition the existing task. `InputRequired` creates only when necessary.
Returning a normal value or completed `RunResult` without task ownership instead returns a
Message. Tool returns retain their tool meanings; they do not unconditionally create tasks.

Declared `@task` work owns its lifecycle independently of the HTTP handler. Exposing it over
A2A preserves that execution's task ID rather than allocating an outer task. Exact endpoint
registration/direct-start APIs remain in [design review](proposals/a2a-tasks.md).

For a model-driven backend, configure `output_type` to distinguish an application question
from a final result, then map the completed output to `InputRequired` or `Completed` here.
First propagate native noncompleted run outcomes. A special `ask_customer` tool is unnecessary;
see the [Tau integration](proposals/a2a-tasks.md#tau-backend-and-imported-agents).

## A message while a turn is running

Two texts seconds apart, a person who keeps typing, two agents calling at
once: each endpoint says what happens, per channel. A message with
`livekit/kind: delegation` selects `delegation`, even when `livekit/channel`
is set. Otherwise the channel is `livekit/channel`, or `a2a` when absent.

| Policy       | Behaviour                                                                                                                                                                                                                                                                      | Default for                      |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------- |
| `queue`      | each message waits for the running turn, then gets its own turn and its own reply, in the order the messages arrived; nothing merged, nothing cancelled. A message that names a working task is that task's next turn instead: the running turn's answer, question, failure or `Working` is not the task's outcome, and both requests end with the next turn's outcome on the one task | `a2a`, `delegation`, and unlisted channels |
| `batch`      | messages are queued and answered together after `debounce`; correlate their request receipts without manufacturing or merging business tasks. Messages share a turn when they all name the same task, or when none names a task, and a delegated message shares none with a direct one; a message with another destination starts the next one. A message that names a working task is that task's next turn, as under `queue`                                    | `sms`, `whatsapp`, `email`       |
| `concurrent` | runs take no lease and may overlap; they append to the history and cannot save application fields or routing state. Only for endpoints that do not write application data                                                                                                                                      | opt-in                           |
| `reject`     | the request fails with `UnsupportedOperationError`; include `runningTaskId` only when actual tracked work exists. Rejecting admission does not create a task                                                                                                      | opt-in                           |
| `live` | one managed conversation serializes model turns while admitted tool bodies continue; each incoming message retains its request/result correlation and optional task destination | opt-in |

```python
@server.a2a_session(
    endpoint="support",
    description="Orders, returns and refunds.",
    inbox={"a2a": "queue"},                   # overrides part of the default map
    debounce=timedelta(seconds=1),            # one value for every channel, or a map by channel
)
async def support(ctx: A2ASessionContext):
    ...
```

`inbox` is one policy for every channel or a map that
overrides part of the default. `debounce` is the wait before a turn starts
so a burst has landed, under `batch` and `queue`: two seconds
for `sms`, `whatsapp` and `email` and zero for `a2a` and `delegation` by
default. Under `queue`, a message that has not had its turn
after `wait_timeout` (a `timedelta`, a minute by default) fails `lease-timeout`, unless it
names a task that is still open or a waiting message names its task; under `batch` it keeps waiting, since the run that drains
the inbox owns its messages. `debounce` and `wait_timeout` are `timedelta`s.

### Live managed conversations

Use `inbox="live"` when a backend must accept new input while a long-running tool continues:

```python
@handler.a2a_session(endpoint="booking", inbox="live")
async def booking_endpoint(ctx: A2ASessionContext):
    app = await ctx.store.load_context(App(services=services))
    return await booking.run(ctx.message, context=ctx.store.bind(app))
```

The binding selects one native conversation owner. Useful progress or an input request can
release the foreground while the original tool body remains owned. A subsequent human message
can run another turn; model invocations are serialized. The tool's progress, exact output,
checkpoint and final result keep their original task and handler output boundary. An unrelated
turn cannot consume them. Finalizing a handler waits for its admitted output.

A new unaddressed message reaches the current local agent without automatically creating a task.
An answer without a task ID gets its own task and completes the waiting one; other messages leave it waiting.
An explicit `taskId` selects existing work under the [A2A continuation contract](protocol/a2a.md#answering-a-task);
a message that names a working task is a turn of that task beside its running tool.
While the tool runs, that turn's reply is progress of the task and its `working` status
message; every request of the task stays open and ends with the task's one outcome.
The reply to a follow-up reaches the stream of the request that sent it, also when the task ends
right after. A `message/send` request has no stream and gets only the outcome.
A handler that waits in `agent.run` for the task's outcome gets it once it is saved. A task that
failed, was rejected or was cancelled raises there; one that another handler answered without
`agent.run` gives a completed result with the answer's text. One that another handler answered
`Working`, with nothing of the task left to run, gives a result without output: the exchange ended
and the task is still `working`. While a tool of its own message runs, the handler gets the outcome
when that tool ends.
The handler whose own turn ended gets that turn's result before the save, also when a newer message
then replaces it, and its context and application writes are kept.
The last turn to end gives the outcome: while a picked-up message has not had its turn, no end of
another turn is sent, whether an answer, a question, a failure, a rejection, a `Working` or a
handler's own cancellation. A handler that returns or raises without `agent.run` has had its turn; one that never
returns keeps the task open until a client cancels the task, which stops all of its handlers.
A handler keeps all of its context and application writes, or none when another handler saved
that context after this one loaded it and the two differ: its run then ends `failed` with
`context-version-conflict`, and so does the task when this handler was to give its outcome.
Canceling one task targets that task's owned work; it does not cancel other admitted tasks.
An opaque handler that has not entered managed execution still owns its own cancellation and
output. Its committed dialogue is observed by the managed conversation without replaying it
as a new human turn or granting approval.

Closing an SSE observer detaches observation; the endpoint continues owned work and final
storage commits. Endpoint shutdown and explicit task cancellation settle that work through
its owner. Applications do not create another scheduler or retain a Python parent coroutine.
See [delegation](delegation.md#long-work-on-a-backend) for frontend behavior and delivery guarantees.

## Tasks on the wire

Endpoint invocations are exposed as A2A tasks. The [protocol task contract](protocol/a2a.md#tasks)
owns states, method parameters, streaming order, cancellation and reconnect
behavior. [Answering a task](protocol/a2a.md#answering-a-task) defines continuation
of input-required work and task merging; [metadata keys](protocol/a2a.md#metadata-keys)
defines every LiveKit key and its exact location.

The server makes submission durable before publishing the submitted task. Its
[request policy](#a-message-while-a-turn-is-running) controls admission and
batching. Handler outputs follow [handler outcomes](#handler-outcomes).
Endpoint clients and browser access follow the [client API](clients.md).
