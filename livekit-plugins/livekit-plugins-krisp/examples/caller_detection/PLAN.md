# AI Caller Detection for LiveKit: development plan for this repo

Status, 2026-12-28: steps 2 to 6 are implemented on branch `feature/ai-caller-detection` and
need validation on live calls. Step 1 (room spike) is not done.
See "Implementation status" below.

This is the engineering plan for building the AI Caller Detection connector in
`livekit-agents-fork-sdk`. It turns the product plan and the API spec into modules, branches,
tests and an order of work.

- Product plan: <https://claude.ai/artifact/MSjvVaYEEYz9HURSyiRidL>
- API spec: <https://app.notion.com/p/43a92f5cd1bb80ed9be9f51d5c15d5f7> ("Krisp AI Caller Detection API")

## Goal

A hidden LiveKit agent joins a SIP call, streams the caller's audio to
`wss://streaming.krisp.ai/vs/aicd` in `screening` mode, and publishes one result (verdict plus a
synthetic score) as a room data message and an OpenTelemetry event. A demo bot reads the result
and drops the call or switches to a cheaper model. The January demo runs on our own test calls in
our own LiveKit project.

Out of scope here: `continuous` mode, a Krisp-hosted connector, a UI, changes to the detection
model, and detection-quality testing of the Modulate models (task 1 of the product plan, which
runs in parallel and doesn't need this repo).

## Implementation status

| Step | State | Notes |
|---|---|---|
| 0. Prepare the fork | Done | The branch is rebased on `krispai/livekit-agents-fork-sdk` `main` of 2026-12-24 (`livekit-agents@1.9.7`), which already contains the turn and interruption prediction work |
| 1. Room spike | Not done | Needs a LiveKit project and a test phone number |
| 2. Detection client | Done, tested | `livekit/plugins/krisp/caller_detection.py`. 41 hermetic tests in `tests/test_krisp_caller_detection.py`. Also run over a real WebSocket against a local stand-in for the API. Not yet run against the real API |
| 3. Connector | Written, not run | `examples/caller_detection/connector.py`. Passes lint and strict type checks. Never run in a room |
| 4. Publish results | Written, not run | Data message and OpenTelemetry span in `connector.py` |
| 5. Demo bot | Written, not run | `examples/caller_detection/demo_bot.py` |
| 6. Package | Written, not built | `Dockerfile`, `.env.example`, dispatch rule example and `README.md` in the same folder. The image was never built |

The live test against the real API (`pytest.mark.plugin("krisp")`) listed under "Tests" is not
written yet.

Two things differ from the design below:

- The sender keeps a 40 ms cushion of audio before it starts, and again after it runs dry.
  Without it, a frame arriving a moment late put a silent message in the middle of speech.
- There is no `caller_left` reason. When the caller leaves, the client sends `end_of_audio` and
  reports the API's own reason, `end_of_audio`. Two client-side reasons were added:
  `connection_lost` and `not_configured`.

What to validate on live calls is listed in `README.md` in this folder.

## What the request asks for, and where this plan covers it

The request is Karen's message after the Konecta demo of 2026-12-23
(<https://krispai.slack.com/archives/C0AV0014CFR/p1798110382473639>).

| Ask | Covered by | Status |
|---|---|---|
| Krisp joins the LiveKit room as a third participant and listens to the caller | Connector: hidden agent, subscribes to the SIP caller only | Planned, steps 1 and 3 |
| Detect AI callers and return a verdict with a score | Detection client and result type | Planned, steps 2 and 4 |
| Konecta sets the threshold, then drops the call or moves it to a cheaper model | The connector publishes the score and applies no threshold itself. The demo bot shows both actions | Planned, step 5 |
| Detection events in OpenTelemetry format | "OpenTelemetry output" below | Planned, step 4 |
| No API changes; start with screening mode | Client uses the API as specified, `screening` only | Met by design. The one workaround is the score mapping |
| EU data residency | Endpoint is a setting (`KRISP_AICD_URL`) | Connector is ready for it; the EU endpoint itself is outside this repo |
| Very low price per minute | The connector leaves the room once screening ends, so the extra agent costs Konecta seconds per call, not the full call | Partly. The API price is a commercial decision outside this repo |
| Part of Konecta's platform, used with their own customers | Runs in Konecta's LiveKit project with their Krisp key. Hello `metadata` is the hook for a customer or tenant ID | Hook only. No per-customer keys, limits or reporting are planned |
| A simple demo for the January follow-up call | Steps 0 to 5 | See "Effort and the January demo" |
| "Do you see any issues with this approach?" | "Risks and open points" | Answered there |

## One decision to confirm first

The product plan says the connector gets its own repo (for example
`krispai/livekit-caller-detection`) and that we don't use this fork, because that would tie
Konecta to a fork of LiveKit. This plan develops in the fork anyway, and avoids that tie with one
rule:

> **Nothing in the caller-detection code may depend on a change to `livekit-agents` core.** It
> uses only public APIs of the released `livekit-agents` and `livekit` packages.

With that rule the code runs against PyPI `livekit-agents`, and it can be lifted into a standalone
repo, or proposed upstream, without rework. The work is split so each half can go either way:

| Half | Where in this repo | Where it can go later |
|---|---|---|
| Detection client (WebSocket, pacing, result) | `livekit/plugins/krisp/caller_detection.py` in the Krisp plugin | Upstream LiveKit, as a small class in the existing plugin |
| Connector service and demo bot | `livekit-plugins/livekit-plugins-krisp/examples/caller_detection/` | Standalone repo shared with Konecta |

If the standalone repo is still the preferred home, steps 2 to 6 below apply unchanged; only the
paths differ.

## State of the repo when work started

- `main` of `krispai/livekit-agents-fork-sdk` is at `livekit-agents@1.9.7` (2026-12-24).
- The Krisp plugin (`livekit-plugins/livekit-plugins-krisp`) contains noise reduction
  (`viva_filter.py`), turn taking (`turn_detector.py`) and interruption prediction
  (`interruption.py`). It had no HTTP or WebSocket code.
- `livekit/plugins/krisp/__init__.py` imports `viva_filter`, which imports
  `livekit.plugins.krisp_internal` at module load. So importing anything from the plugin needs
  the closed-source `livekit-plugins-krisp-internal` wheel installed.
- Useful prior art in core:
  - `livekit-agents/livekit/agents/voice/amd/detector.py`: answering machine detection. Same
    shape of problem: wait for the SIP participant, listen, emit one prediction, record a span.
  - `tests/fake_turn_detector_ws.py`: an in-process fake of an `aiohttp` WebSocket, the pattern
    the hermetic tests follow.
  - `WorkerPermissions.hidden` in `livekit-agents/livekit/agents/worker.py`, and
    `AutoSubscribe.SUBSCRIBE_NONE` in `job.py`.

## Design

### Detection client: `caller_detection.py`

A class that knows nothing about rooms or SIP. It takes audio frames in and gives one result out.

```python
detector = krisp.AICallerDetector(api_key=..., mode="screening")   # KRISP_API_KEY by default
async with detector.stream(metadata={"call_id": room_name}) as stream:
    stream.push_frame(frame)          # rtc.AudioFrame, any rate; resampled to 16 kHz mono
    result = await stream.result()    # CallerDetectionResult, never raises for API failures
```

Behaviour, each item traced to the API spec:

- **Connect.** `aiohttp` WebSocket from `utils.http_context.http_session()`, as other plugins do.
  Header `Authorization: Api-Key <key>`. Send the hello as JSON text right after connecting (the
  limit is 15 s), then wait for `ready` and log `request_id`.
- **Pacing.** A sender task emits one 20 ms message (640 bytes) every 20 ms on a monotonic clock.
  It takes audio from a small jitter buffer and sends zeros when the buffer is empty. This keeps
  the stream at real time during mute, hold and packet loss; the API closes a session that falls
  below half of real time after the first 30 s. If the buffer grows past a cap (proposed 500 ms),
  the oldest audio is dropped, since the API also forbids bursts.
- **Receive.** Track the latest `verdict`. Finish on `end`. On `error`, branch on `error.code` and
  `details.retryable`, never on message text.
- **Shutdown.** When the caller leaves before a verdict, send `{"type": "end_of_audio"}` and wait
  up to 18 s for `end`.
- **Retry.** At most one retry, as a new session with a new hello, and only for retryable
  failures: connect failure, close codes 1011, 1012 and 1013, and `session_idle_timeout`. Honour
  `retry_after_ms`. Auth, billing and concurrency errors (close 1008) aren't retried.
- **Never blocks the call.** Every failure path resolves to a result with `verdict="unknown"` and
  a reason. An overall deadline (proposed 30 s from the first caller audio) guarantees a result.

Result type:

| Field | Source |
|---|---|
| `verdict` | `end.verdict`: `human`, `uncertain`, `suspicious`, `synthetic`, `unknown` |
| `synthetic_score` | `1 - confidence` when the verdict is `human`; `confidence` for `uncertain`, `suspicious` and `synthetic`; `None` for `unknown` |
| `reason` | `end.reason`, or a client-side reason: the API `error.code`, `connect_failed`, `timeout`, `caller_left` |
| `speech_ms`, `audio_ms` | from `end` |
| `request_id` | from `ready` |

The score mapping lives in one function. It is an approximation until the API returns a single
synthetic score, and it is the one place to change when that happens.

### Connector: `examples/caller_detection/connector.py`

An `AgentServer` with no `AgentSession`.

- **Dispatch.** Registered with an explicit `agent_name` (proposed `krisp-caller-detection`), so
  it starts only when a SIP dispatch rule names it next to the voice bot.
- **Permissions.** `WorkerPermissions(hidden=True, can_publish=False, can_publish_data=True)`.
- **Audio.** Connect with `AutoSubscribe.SUBSCRIBE_NONE`. Wait for the participant whose kind is
  `PARTICIPANT_KIND_SIP`, subscribe to that participant's microphone track only, and read it with
  `rtc.AudioStream.from_track(..., sample_rate=16000, num_channels=1)`. The bot's audio is never
  subscribed.
- **Result delivery.** One JSON data message, reliable, on topic `krisp.caller_detection`, with
  the result fields plus `room`. The same fields go out through OpenTelemetry, described below.
- **Privacy.** No audio is written anywhere. The SIP participant identity and the `sip.*`
  attributes can contain the phone number, so they are never logged, never put in events, and
  never sent as hello `metadata`. The call is identified by room name only.
- **Exit.** After publishing, the job shuts down, so the extra agent is in the room only for the
  screening window.
- **Settings.** Environment variables: `KRISP_API_KEY`, `KRISP_AICD_URL` (to point at stage or
  the EU endpoint), `KRISP_AICD_AGENT_NAME`, `OTEL_EXPORTER_OTLP_*`, plus the usual `LIVEKIT_*`.

### OpenTelemetry output

Konecta asked for detection events in OpenTelemetry format; today the API offers only webhooks.
The connector produces them itself, so the API doesn't change.

- **What is emitted.** One span per screening, named `krisp.caller_detection`, lasting from the
  first caller audio to the result. It carries one span event, `krisp.caller_detection.result`.
- **Attributes**, on both the span and the event: `krisp.caller_detection.verdict`,
  `.synthetic_score`, `.reason`, `.speech_ms`, `.audio_ms`, `.request_id`, `.mode`, and
  `livekit.room.name`. No phone number, participant identity or audio. None of these are
  personal data, so they aren't given the `lk.pii.` prefix and survive PII filtering.
- **How it reaches Konecta's collector.** The connector builds a tracer provider with an OTLP
  exporter and registers it with `livekit.agents.telemetry.set_tracer_provider`, the same way
  `examples/voice_agents/otel_trace.py` does. The endpoint and headers come from the standard
  `OTEL_EXPORTER_OTLP_ENDPOINT` and `OTEL_EXPORTER_OTLP_HEADERS` variables. With no endpoint set,
  nothing is exported and the data message still works.
- **To confirm with Konecta.** Whether a span event is what their pipeline expects, or an
  OpenTelemetry log record. Both carry the same attributes, so adding the second is small, but
  the names above become a contract once they build alerts on them.

### Demo bot: `examples/caller_detection/demo_bot.py`

A simple voice agent on the same dispatch rule. It listens for the `krisp.caller_detection`
message and applies `SYNTHETIC_THRESHOLD`. The action is set by `ON_SYNTHETIC=drop|downgrade`:
delete the room, or swap the session's LLM for a cheaper one. With the connector stopped it must
behave as a normal bot.

## Work plan

Task numbers in brackets refer to the product plan's work plan.

| # | Step | Output | Done when |
|---|---|---|---|
| 0 | **Prepare the fork.** Sync `main` with upstream, branch `feature/ai-caller-detection` | Branch on current upstream | `make check` and `uv run pytest --unit` pass on the branch before any change |
| 1 | **Room spike** [2]. Throwaway hidden agent on a SIP dispatch rule next to a trivial bot | Notes in the PR, a WAV of one call for listening | A real phone call gives clean caller-only 16 kHz audio, and the bot receives a data message sent by the hidden agent |
| 2 | **Detection client** [3]. `caller_detection.py`, exports in `__init__.py`, fake WebSocket | Module plus hermetic tests | Unit tests below pass; a WAV file streamed through the class against the real API returns a result |
| 3 | **Connector** [3]. `connector.py` using the client and the spike's findings | Runnable agent | 20 test calls in a row end with a result or a clear reason |
| 4 | **Publish results** [4]. Data message, OpenTelemetry event, score mapping | Message schema in the README | The bot and an OpenTelemetry collector receive the same result |
| 5 | **Demo bot** [5]. Threshold, drop, downgrade | `demo_bot.py` | Both actions work on a live call; the bot works with the connector stopped |
| 6 | **Package** [6]. Dockerfile, settings table, setup guide with a dispatch-rule example | `examples/caller_detection/README.md`, `Dockerfile` | Someone outside the project sets it up from the guide alone |

Steps 1 and 2 don't depend on each other and can run at the same time. Step 6 can finish after
the demo if time is short.

Suggested pull requests, all into `feature/ai-caller-detection`: one for step 2, one for steps 3
and 4, one for steps 5 and 6. The spike isn't merged.

## Effort and the January demo

The request asks whether a simple demo can be ready for the follow-up call in January. No date is
set for that call yet. The figures below are rough estimates for one engineer who knows
`livekit-agents`; they haven't been reviewed by the team that would do the work.

| Step | Estimate |
|---|---|
| 0. Prepare the fork | 0.5 day |
| 1. Room spike | 1 to 2 days, mostly SIP trunk and phone number setup |
| 2. Detection client and unit tests | 3 days |
| 3. Connector | 2 days |
| 4. Publish results, OpenTelemetry | 1 to 2 days |
| 5. Demo bot | 1 to 2 days |
| 6. Package and guide | 1 to 2 days, can follow the demo |

That is about two working weeks to a demo, without step 6. So a demo in the second half of
January is realistic if work starts in the first week of January and a LiveKit project with a
test phone number is available from day one.

The connector is not the main risk to the date. Detection quality is: on 2026-12-23 some of
Mischa's Gemini Live, ElevenLabs and HeyGen samples got past detection. That work (task 1 of the
product plan) doesn't touch this repo, and a working connector can't make up for a wrong verdict
in a live demo.

## Tests

Hermetic, in `tests/test_krisp_caller_detection.py` with `pytestmark = pytest.mark.unit`, driven
by a fake WebSocket modelled on `tests/fake_turn_detector_ws.py`:

- Hello is the first message and has the required fields.
- Over a simulated 10 s with gaps in the input, the bytes sent stay within one frame of real
  time, and gaps are filled with zeros.
- Every message is 640 bytes; no odd-length message is ever sent.
- `screening_complete` for each verdict gives the expected `synthetic_score`.
- Caller leaves early: `end_of_audio` is sent and the `end` verdict is returned.
- No `end` within 18 s gives `unknown` with reason `timeout`.
- `capacity_exhausted` with `retry_after_ms` retries once after the wait; a second failure gives
  `unknown`.
- `invalid_api_key` and `concurrency_limit_exceeded` aren't retried and give `unknown` with the
  error code as the reason.
- Connection dropped mid-stream retries once as a new session.
- No log record or event contains the participant identity.

Live, in the plugin's own tests with `pytest.mark.plugin("krisp")`, skipped without
`KRISP_API_KEY`: stream one human and one synthetic WAV and check that a result arrives.

Manual, on real calls: the failure cases from the product plan (early hang-up, silent caller, API
unavailable, invalid key) and its go/no-go list.

## Risks and open points

| Point | Why it matters | Proposed handling |
|---|---|---|
| A hidden agent might not be allowed to publish data | Result delivery depends on it | Step 1 proves it before anything is built on it. Fallback: join visible with a recognisable identity |
| Data messages aren't replayed | A bot that joins after the result misses it | Screening needs at least 4 s of speech, so the bot is normally present. If step 1 shows a race, the connector re-sends when a participant joins |
| Importing the plugin needs the closed-source wheel | The connector image would pull `livekit-plugins-krisp-internal` though it does no noise reduction | Decide in step 2: import `viva_filter` lazily, or accept the extra wheel for the demo |
| `synthetic_score` for `unknown` | The product plan says the score is always 0 to 1 | This plan proposes `null`, so a threshold can't mistake "no result" for "human". Needs agreement |
| "During the call" may mean more than the first seconds | The request says detect AI callers during the call; screening gives one verdict at the start and then stops | Start with screening, as the request suggests. The client takes `mode` as a parameter, so `continuous` is a later addition, not a redesign. Ask Konecta whether a caller can change mid-call, for example after a transfer |
| One Krisp key for all of Konecta's customers | Concurrency limits and usage are per key, so one busy customer can exhaust the limit for all | Not solved here. Sending a tenant ID in hello `metadata` at least makes sessions traceable |
| Plugin versioning | `AGENTS.md` forbids editing `version.py` outside release PRs | The feature ships with no version change; a release is a separate step |
| Stage or EU endpoint | The new Modulate model was on stage as of 2026-12-24, and EU hosting isn't live | `KRISP_AICD_URL` makes the endpoint a setting, so no code change is needed |
| Upstreaming | LiveKit's contribution guide asks for an issue to agree scope first | Not part of this plan. Only the detection client is a candidate, after the connector works with Konecta |
