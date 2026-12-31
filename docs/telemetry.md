# Telemetry

Read consumption directly from `result.usage`, `stream.usage`, or
`session.usage`; no exporter or event subscription is required.
[Usage and metrics](usage.md) defines accounting records, scopes, and measurement
availability. This page defines what the framework exports and how an
application receives it.

The framework records traces and metrics for every voice session, text run and
job, and exports them over OTLP. LiveKit Cloud receives them for hosted agents
and agents connected to a Cloud project. An application can also send them to
its own observability backend. Process logs go to standard output.

## Sending telemetry to your backend

Point the framework at any OTLP/HTTP endpoint with the standard environment
variables:

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=https://otlp.example.com
OTEL_EXPORTER_OTLP_HEADERS="authorization=Bearer ${OTLP_TOKEN}"
```

or in code, before the server starts:

```python
from livekit.agents import telemetry

telemetry.configure(
    endpoint="https://otlp.example.com",
    headers={"authorization": f"Bearer {os.environ['OTLP_TOKEN']}"},
    metadata={"deployment": "eu-1"},   # attributes on every span the process exports, Cloud's copy too
)
```

| `telemetry.configure(...)` | Environment | Default |
| --- | --- | --- |
| `endpoint=` | `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT`, `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT` | none: no application destination |
| `headers=` | `OTEL_EXPORTER_OTLP_HEADERS`, `OTEL_EXPORTER_OTLP_TRACES_HEADERS`, `OTEL_EXPORTER_OTLP_METRICS_HEADERS`, `OTEL_EXPORTER_OTLP_LOGS_HEADERS` | none |
| none | `OTEL_EXPORTER_OTLP_COMPRESSION`, `OTEL_EXPORTER_OTLP_TRACES_COMPRESSION`, `OTEL_EXPORTER_OTLP_METRICS_COMPRESSION`, `OTEL_EXPORTER_OTLP_LOGS_COMPRESSION` (`gzip` or `none`) | `none` |
| none | `OTEL_EXPORTER_OTLP_METRICS_TEMPORALITY_PREFERENCE` (`delta` or `lowmemory` for delta) | cumulative |
| `metadata=` | none | none |
| `allow_pii=` | `LIVEKIT_TELEMETRY_ALLOW_PII` | `False` |

A signal's own variable overrides the shared one. The destination speaks OTLP/HTTP protobuf; `OTEL_EXPORTER_OTLP_PROTOCOL` set to anything
else logs a warning and is ignored. Arguments override the environment. A later call replaces the earlier
configuration for records exported afterwards. `OTEL_SERVICE_NAME` and
`OTEL_RESOURCE_ATTRIBUTES` set the resource of what this destination receives.
The destination receives the framework's spans, the application's own spans and
the framework's metrics and job logs.

Backends that accept OTLP (Langfuse, Logfire, Datadog, Honeycomb, Grafana and
an OpenTelemetry Collector) need nothing else. The framework's spans and the
application's spans share trace ids, so the backend shows one trace per
conversation. Export never blocks or fails a conversation.

## Application spans

Use the standard OpenTelemetry API. Spans from application code and from
instrumentation libraries are exported with the framework's own, to LiveKit
Cloud and to the configured endpoint. When the server starts and no tracer
provider is set, the framework installs its own as the global provider.

```python
from opentelemetry import trace

tracer = trace.get_tracer("clinic")

@scheduler.tool
async def find_appointment(ctx: RunContext[PatientContext], last_name: str) -> str:
    """Find the patient's next appointment."""
    with tracer.start_as_current_span("clinic.lookup", attributes={"clinic.id": ctx.context.clinic_id}):
        appointment = await ctx.context.clinic.next_appointment(last_name)
    return f"{appointment.when:%A %H:%M} with {appointment.provider}"
```

`clinic.lookup` is a child of the tool call's `function_tool` span. Tools,
instruction functions, lifecycle hooks and node overrides all run inside the
framework span of their invocation, including after an error or a
cancellation.

An application that installs its own `opentelemetry-sdk` `TracerProvider`, before
starting the server, keeps it: its processors and exporters receive its spans as
before, and the framework also exports them with the session's telemetry. A
provider that is not the SDK's is left alone;
its spans are not exported by the framework.

Model requests, tool calls and agent turns follow the OpenTelemetry GenAI
semantic conventions, so GenAI-aware backends show them without extra setup.
`set_capture_content` below adds request and response messages.

## Distributed traces

A fast brain's call to its slow brain continues one trace. `RemoteAgent` sends
the current span as the W3C `traceparent` header of each A2A request, and the
endpoint runs the turn the request starts under it. A job continues the trace of
the worker that dispatched it the same way.

## Content and PII

| `livekit.agents.telemetry` | Purpose |
| --- | --- |
| `set_capture_content(enabled)` | GenAI message capture: whether model request and response messages (`gen_ai.input.messages`, `gen_ai.output.messages`) and judge explanations are recorded on spans |
| `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true` | The same setting from the environment, read at import |

GenAI message capture is on by default; set the environment variable to `false`
(or `0`, `no`, `off`) or call `set_capture_content(False)` to turn it off. A
change applies to spans recorded afterwards.

Conversation data (transcripts, responses, tool arguments and output, chat
history, evaluations) is governed per destination:

| Destination | Receives conversation data | Controlled by |
| --- | --- | --- |
| LiveKit Cloud | yes, as the session view needs it | the session's recording options; for a project with PII redaction, LiveKit Cloud removes personal data from traces and logs and redacts the transcript and recording before storing them |
| Application endpoint | only with `allow_pii=True` | `telemetry.configure(allow_pii=)` or `LIVEKIT_TELEMETRY_ALLOW_PII` |

Each destination filters its own copy; one destination's policy cannot change
another's data.

## LiveKit Cloud

Cloud recording defaults to on for RTC and A2A. A2A requires a Cloud
observability endpoint and project API key and secret. Each A2A session, one
call of the endpoint's handler, uploads once when the handler returns: its
message, then the new messages and usage of every run it completed, or the
handler's own reply when it ran none. The report and transcript exclude
item IDs already in the thread's saved partition history. A new message with
the same text and a different ID still counts. Standalone text runs have no
Cloud recording target.

An A2A session has no room or job. Its `lk.thread_id` and a new `lk.a2a.run_id`
identify its report, logs, spans and metrics.

Set `AgentServer(record=...)` for all sessions. Override it with
`VoiceSession.start(record=...)` or `a2a_session(record=...)`. A boolean
sets all signals. A dictionary changes only the supplied keys. Only the
primary RTC session can record, and the job must allow recording.

```python
server = AgentServer(record=False)

await session.start(agent)
session.update_options(record={"audio": True})  # Upload the whole call at session end.
session.update_options(record={"audio": False})  # Skip the upload if this stays off.
```

An A2A endpoint's settings are fixed for all its sessions. For RTC, updates before startup override the server defaults. Explicit settings
in `start(record=...)` take precedence. If recording is being initialized or
another recording update is in progress, a new recording update raises an error.

- **RTC captures audio locally even with `record=False`.** Capture starts
  with the primary session when the job permits recording. Changing `audio`
  only controls upload. If enabled at session end, the upload includes the
  entire call, including intervals when upload was off. A2A never captures audio.
- The final `transcript` setting controls the full transcript and the chat items
  in the session report. Other report records, such as the summary, can still
  be sent while any recording signal is on.
- `logs` controls job logs sent to Cloud through OTLP or hosted collection.
  Disabling logs stops new records. Re-enabling skips the disabled interval.
  Earlier records already sent to Cloud or written to the collector's file remain.
- `traces` applies as each span ends. Disabling traces discards queued spans.
  It cannot recall requests already in flight or data already uploaded.
  Metrics follow whether any signal is enabled.
- Set `redaction` at startup. Redacted audio requires transcript upload.
  These controls leave worker and prewarm logs and your own OTLP exporter unchanged.

For RTC, `rtc_session(on_session_end=)` receives the `JobContext` before
upload. Call `ctx.make_session_report()` to build the local report.

## Product statistics

Separately from your telemetry, an agent connected to LiveKit Cloud sends LiveKit
anonymous product statistics about how the framework, its plugins and its features are
used, so LiveKit can decide what to build and maintain. They are never shown in your
dashboard, never billed, and never contain customer data.

- Where: `https://<your LiveKit Cloud host>/observability/productstats/agents/metrics/otlp/v0`,
  signed with your project's key, once a minute per process. Nothing is sent when
  `LIVEKIT_URL` is not a LiveKit Cloud URL.
- Opt out with `LIVEKIT_PRODUCT_STATS=0` or `DO_NOT_TRACK=1`, read once when the
  process starts. Opting out does not affect your observability data, and
  turning observability off does not opt out.

### What is collected

This list is complete: nothing else is sent. Every value is a closed set or a bounded
identifier, never content.

Naming, the same everywhere below:

- Every key starts with `lk.product.agents.`; the tables leave that prefix out.
- A session is one call (`rtc_session`) or one text request (`a2a_session`).
- A label that belongs to one metric is named under it (`model.transcription_delay.endpointing`).
- Values LiveKit defines are lowercase with underscores (`agent_as_tool`). A plugin id keeps
  the hyphens of its package name (`livekit-inference`).

**Process**

Sent once per process, with every export.

| Key | Example | Meaning |
| --- | --- | --- |
| `service.name` | `livekit-agents` | The sender; the only key without the prefix |
| `framework.version` | `2.0.0` | The `livekit-agents` version |
| `runtime.name` | `python` | The runtime the agent runs on: `python`, `node` or `bun` |
| `runtime.version` | `3.12.4` | That runtime's version |
| `os`, `arch` | `linux`, `aarch64` | The platform |
| `runner.cmd` | `start` | The command that started the process: `dev`, `console`, `simulation`, `start`, or `none` when no `lk agent` command ran |
| `runner.kind` | `production` | What the process is: `production`, `development`, `ci` or `unknown` |
| `storage` | `agent_db` | Where threads are stored: `agent_db`, `sqlite` or `none` |

`runner.kind`, first match: `ci` when `CI=true`; `production` on LiveKit Cloud;
`development` for `dev`, `console` and `simulation`, and for `start` on macOS or Windows;
`production` for `start` on Linux; `unknown` otherwise.

**Models**

Every model metric carries the same four labels:

| Label | Values |
| --- | --- |
| `model.kind` | `stt`, `tts`, `llm`, `realtime`, `duplex` |
| `model.plugin` | the code that runs: a plugin id (`deepgram`, `openai`), `livekit-inference` for LiveKit Inference, `custom` for any class outside a LiveKit plugin |
| `model.provider` | the vendor whose model runs, as the model declares it (`deepgram`, `cerebras`) |
| `model.name` | the vendor's own id for the model (`nova-3`, `gpt-4o-mini`) |

Plugin and provider are usually the same name. Both are kept because one plugin can reach
several vendors: the plugin says which code to maintain, the provider says which vendor
people use.

| Setup | `model.plugin` | `model.provider` | `model.name` |
| --- | --- | --- | --- |
| The Deepgram plugin | `deepgram` | `deepgram` | `nova-3` |
| LiveKit Inference with `deepgram/nova-3:en` | `livekit-inference` | `deepgram` | `nova-3` |
| The OpenAI plugin pointed at Cerebras (`openai.LLM.with_cerebras()`) | `openai` | `cerebras` | `llama-3.3-70b` |

- One model has one provider and one name, however it is reached and in every language.
  Through LiveKit Inference the provider is the vendor behind it, never `livekit`, and the
  name loses its vendor prefix and its options: `deepgram/nova-3:en` is `deepgram` and
  `nova-3`. So one query compares a model across plugins and Inference.
- No table maps names, in the framework or anywhere else. The provider is the name the
  model declares for itself: a plugin names its vendor where the vendor is chosen
  (`openai.LLM.with_cerebras()` declares `cerebras`), and LiveKit Inference takes it from
  the model string. The model name is the vendor's id as the application gave it; nothing
  is renamed or grouped, so a dated snapshot (`gpt-4o-mini-2024-07-18`) stays itself.
- A model that declares no provider, like a plugin given only a base URL, is `unknown`:
  its host name is never sent.
- A plugin id is the last part of the package name, the same in every language:
  `livekit-plugins-deepgram` in Python and `@livekit/agents-plugin-deepgram` in Node are
  both `deepgram`.
- LiveKit Inference is recorded like any other model. The Inference service keeps its own
  usage records, and those, not these, are the ones billing uses. Only the `inference`
  models get the `livekit-inference` id, by what they are, never by the code they share:
  an OpenAI-compatible plugin is always recorded under its own id.
- The framework records these around every model; a plugin never does. A plugin written in
  Python is counted exactly like a built-in one, and cannot add, change or skip a
  statistic. A model that does not report its provider or name appears as `unknown`.

Usage: the unit is the metric, and the kind of model is only a label.

| Metric | Type | Counts |
| --- | --- | --- |
| `model.requests` | counter | Requests made to the model: one LLM completion, one TTS synthesis, one STT stream (one recognition for a non-streaming STT) |
| `model.input_tokens` | counter | Tokens the model consumed, as its provider reports them |
| `model.output_tokens` | counter | Tokens the model produced, as its provider reports them |
| `model.characters` | counter | Characters of text the model was given to speak |
| `model.audio_duration` | counter, seconds | Audio the model heard (an STT) or spoke (a TTS) |

A model adds to each unit it is measured in and to no other:

| Model | Adds to |
| --- | --- |
| An LLM | `requests`, `input_tokens`, `output_tokens` |
| A TTS billed by characters | `requests`, `characters`, `audio_duration` |
| A TTS billed by tokens | `requests`, `input_tokens`, `output_tokens`, `characters`, `audio_duration` |
| A streaming STT | `requests`, `audio_duration` |

A new way of measuring a model is one new unit, never a metric for one kind of model.

Latency:

| Metric | Type | Measures |
| --- | --- | --- |
| `model.ttft` | histogram, seconds | Time to the first token of an LLM, realtime or duplex response |
| `model.ttfb` | histogram, seconds | Time to the first audio of a TTS request |
| `model.transcription_delay` | histogram, seconds | Time from the end of the person's speech to the STT's final transcript, once per turn |

The transcription delay starts at the end of speech, which the STT does not always decide.
So it alone has a fifth label, `model.transcription_delay.endpointing`: `vad` when the
session's VAD ended the speech, `stt` when the STT detects the end of speech itself.

- A turn whose final transcript arrived before the end of speech has no delay to measure:
  it records nothing, never a zero. So does a turn whose end of speech was not detected.
- Delays are compared only within one `endpointing` value, as medians and percentiles per
  provider and model. A `vad` delay includes the VAD's silence window; an `stt` delay
  includes the STT's own.

**Sessions**

`sessions` counts sessions, once each when the session ends. Its labels are read
together, so the combinations are visible.

| Label | Values |
| --- | --- |
| `session.entrypoint` | `rtc_session`, `a2a_session` |
| `session.topology` | `single`: one agent for the whole session; `handoff`: one agent replaced another; `agent_as_tool`: a local agent was called as a tool; `both`: a handoff and an agent as a tool |
| `session.delegation` | `none`: everything ran in this process; `remote`: a `RemoteAgent` was called |

**Voice sessions**

`voice.sessions` counts voice sessions, once each when the session starts, with the
configuration it starts with.

| Label | Values |
| --- | --- |
| `voice.pipeline` | `stt_llm_tts`, `realtime`, `realtime_tts` (a realtime model with a separate TTS), `duplex` |
| `voice.turn_detection` | `vad`, `stt`, `realtime_llm`, `manual`, or `model` for a turn detection model |
| `voice.interruption` | how the session decides that the person is interrupting: `adaptive` (the interruption model classifies overlapping speech), `vad` (any detected speech interrupts), `off` (interruptions disabled) |
| `voice.false_interruption` | whether a false interruption pauses the agent's speech and resumes it: `on`, `off` |

**Features**

One counter per feature, each counting the sessions that used it. A session adds 1 to a
counter the first time it uses that feature, and never more than 1. The counters are
independent: a session that used MCP and `override_options` adds 1 to each of those two,
and nothing to the others.

| Metric | Counts the sessions that |
| --- | --- |
| `feature.mcp` | ran an agent that has an MCP toolset |
| `feature.update_options` | called `session.update_options(...)` |
| `feature.override_options` | entered `session.override_options(...)` |
| `feature.background_audio` | played background audio |
| `feature.language_switch` | heard the person change language: the STT reported a different language than earlier in the session |
| `feature.model_switch` | changed a model while running: a different STT, TTS, LLM or realtime model than the one they started with |

A feature that needs more than a count gets labels on its own counter. One does so far:
`feature.model_switch.kind` is the kind of model that changed, `stt`, `tts`, `llm` or
`realtime`. A session adds 1 for each kind it changed, however the switch is made
(`update_options`, `override_options`, or an agent that brings its own model): one that
swapped its TTS twice and its LLM once adds 1 under `tts` and 1 under `llm`.

**Never collected**

- Content: transcripts, prompts, replies, tool arguments or results, audio.
- Names and ids of rooms, participants, jobs, threads, agents, tools, endpoints or
  application-defined tasks; host names, user names or paths.
- Failures, retries, fallbacks, reconnects, crashes, stalls and job outcomes.

Product statistics are Telemetry Data under section 7.2 of the LiveKit Terms of
Service.

## Logs

Each process writes its logs to standard output; every record a job writes
carries its `room_id`, `job_id` and agent identity. A record written for a
conversation thread also carries `lk.thread_id`: the job's thread, an A2A
turn's, or the one a run's or session's own storage opened. The key is omitted
until the thread is resolved and when there is none; once one is resolved it
replaces an `lk.thread_id` passed in `extra`. Spans carry the same key.

A record written for a request also carries `lk.channel`, with or without a
thread:

| Source | `lk.channel` |
| --- | --- |
| Call | the channel its dispatch names (`voice`, `chat`, `phone`, `sms`, `email`, `a2a`), else `voice` |
| Text run that no request started | `chat` |
| A2A delegation | `delegation` |
| A2A message | the non-empty string it names (`sms`, `whatsapp`, `email`, or your own) |
| A2A message that names none | `a2a` |

A batch of messages is on its last message's channel, and a run started inside
a request is on that request's. Spans and LiveKit Cloud metrics carry the same
key; the metrics sent to your own endpoint and Prometheus keep their labels.

The SDK uses `lk.pii.room_name` for the room name. JSON lines and exported job
logs name the code that logged them in `code.file.path`, `code.function.name`
and `code.line.number`; a line from the Rust core has no function name.

A job forwards records that reach the root logger to the application OTLP endpoint
at `/v1/logs`. Set `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT` to use a separate URL.
The application copy follows `allow_pii` independently of Cloud recording. By
default it omits PII fields and exception stacks and replaces exception messages.
Keep sensitive values out of the message body. Put them in `lk.pii.*` fields.

Cloud receives job logs over OTLP when the job records logs. The exporter holds
early logs until the recording decision, subject to its queue limits. If hosted
collection successfully takes over, the SDK writes per-job files for the collector
and skips the Cloud OTLP copy. A failed handoff keeps OTLP active. The session
report uses the Cloud `chat_history` and `evaluations` scopes independently of
the process log switch. These records never go to the application endpoint.

If a job ends before a session decides whether to record logs, hosted collection
uses the server defaults only if the dispatch permits recording. Worker and
prewarm output stays on stdout.
Thread jobs route Python records by context and native records by the job ID
captured by Rust. Raw stdout and stderr, including `print`,
do not pass through the OTLP filter.

A job also tells the LiveKit server the thread it resolved and its channel, so the
server records the thread the job used and not only the one its dispatch named. The
job reports again when its session resolves a different thread. A job that resolves
no thread reports none.

When the dispatch names a channel, the job reports that channel to the server, so
the job's record and `lk.channel` agree.

Known difference: when the dispatch names no channel and the job's primary session
links a SIP participant, the job reports the channel `phone` to the server.
`lk.channel` in logs, spans and Cloud metrics stays `voice` for that call. A SIP
participant that the session does not link leaves the reported channel at `voice`.
The channel stays `phone` after the caller hangs up, until the session links a
participant that is not SIP. When the dispatch names the job's thread but no
channel, and the session links no SIP participant, the job sends no update and
the server records no channel. The report is best effort: a job that exits early,
a full queue or a dropped worker connection can lose it.

## Prometheus

A worker given a `prometheus` listener serves its own state (load, running jobs)
at `/metrics` in the Prometheus text format;
see [listeners](server.md#listeners).

## Migrating telemetry queries

During the transition, the SDK emits both keys when the value is available.
Prefer the current key and fall back to the legacy key for older sessions.
Count each value once. A missing counter stays absent in both spellings.

| Current key | Legacy key |
| --- | --- |
| `lk.room_id` | `lk.room_sid` |
| `lk.track_id` | `lk.track_sid` |
| `gen_ai.usage.text.input_tokens` | `gen_ai.usage.input_text_tokens` |
| `gen_ai.usage.audio.input_tokens` | `gen_ai.usage.input_audio_tokens` |
| `gen_ai.usage.text.output_tokens` | `gen_ai.usage.output_text_tokens` |
| `gen_ai.usage.audio.output_tokens` | `gen_ai.usage.output_audio_tokens` |
| `gen_ai.usage.cache_read.input_tokens` | `gen_ai.usage.input_cached_tokens` |
| `gen_ai.usage.reasoning.output_tokens` | `gen_ai.usage.reasoning_tokens` |

On `job_shutdown`, the legacy boolean `lk.shutdown.user_initiated` is true only
when `lk.shutdown.cause` is `application`. Use the cause to distinguish other
shutdown paths. No removal release has been set for the legacy keys.

The `session_close` span includes `lk.session_usage` as a JSON array of flat
per-model usage rows. The session report keeps the 2.0 usage structure.
For LLM token totals, choose either the `gen_ai.client.token.usage` histogram
sum by `gen_ai.token.type` or the per-modality counters. Adding both counts
the same tokens twice.

When a SIP participant links, the session span copies every `sip.*` attribute
to `lk.sip.*`. Only `sip.phoneNumber` receives the PII marker and appears as
`lk.pii.sip.phoneNumber`. Custom SIP headers can reach third-party exporters
even when `allow_pii` is false. Keep sensitive data out of those headers.

## Reference

The framework's span names, attributes, metrics and records are its telemetry
schema, published as an OpenTelemetry semantic-conventions registry under
`rust/otel/`. How each signal is produced and exported is described in
[telemetry internals](internals/telemetry.md).
