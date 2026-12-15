# Telemetry compatibility for Agents 2.0

This snapshot compares `main` at `33a111b14f`, the `v2.0` base from [#9196](https://github.com/livekit/agents/pull/9196) at
`3036e2afac`, and the local logging port on that base. It covers the Python SDK,
its plugins and the shared Rust implementation. It excludes the separate Node.js repository.

## What to check before switching traffic

| Consumer or query | Evidence | Migration check |
| --- | --- | --- |
| Session and track joins | `main` writes `lk.room_sid` and `lk.track_sid`. The port emits both alongside `lk.room_id` and `lk.track_id`. Cloud also stamps `room_id`. | Read both spellings during rollout. Compare the room SID and track SID against the same call. Keep `job_id` as a separate join key. |
| Cloud session view | The two report scopes and five body names match. Both versions use `agent_session`, `agent_turn`, `agent_speaking`, `llm_node`, `tts_node` and `function_tool`. | Render a pipeline call, a realtime call, a handoff and an interruption. Check parent links, timestamps and the string type of `lk.is_interruption`. A name match alone cannot establish that the UI counts a turn. |
| End-of-turn dashboards | The port emits `lk.eou.model` and `lk.eou.provider` on `eou_detection` when the detector supplies them. | Keep an unknown group so filters do not silently discard these turns. |
| Shutdown alerts | `main` emits the boolean `lk.shutdown.user_initiated`. The port preserves the boolean alongside `lk.shutdown.cause`. Only `application` sets it to true. | Check application shutdown, session close, disconnect, simulation completion, crash and process shutdown separately. Do not cast the string to a boolean. |
| Token and usage dashboards | Both schemas include the dotted GenAI usage keys. The port restores six flat spellings alongside the dotted keys. `session_close` carries flat `lk.session_usage` JSON rows, including usage received during teardown. | Prefer `gen_ai.usage.{audio,text}.{input,output}_tokens`, `gen_ai.usage.cache_read.input_tokens` and `gen_ai.usage.reasoning.output_tokens`. Read one spelling per metric. Compare session totals with report usage. |
| Decision and delegation traces | Only `main` names `decision_model.evaluate`, `decision_fallback_adapter`, `decision_fallback_adapter.recovery` and `delegation`. | Verify feature coverage before treating missing spans as zero calls. A 2.0 `agent_run` is not a proven substitute for `delegation`. |
| Stall alerts | Duration, severity and stack remain. The 2.0 declaration omits `lk.blocking.cpu_time`, `lk.blocking.gc_time` and `lk.blocking.task`. | Keep the duration threshold independent of optional attribution fields. |
| Log searches | Exact message matches against `main` increased from 140 to 294 of 1,673 templates. The two versions have different plugin sets and execution paths. | Use [log changes](log_changes.csv) for the local port. Search by logger, severity, job, status and request ID. Retried requests use `lk.retry.subject`, `lk.retry.attempt` and `lk.retry.delay` in seconds. Error text and conversation fields may disappear under redaction. |
| Collection and privacy | Hosted collection replaces the Cloud OTLP job log path after a successful handoff. The application's OTLP destination applies its own policy. Session report records stay Cloud-only. | Count one Cloud copy with and without hosted collection. Check `logs=False` with transcript recording on. Check redaction and application `allow_pii` independently. Never put sensitive data in a message body or raw stdout. |

The [consumer reference](../telemetry-reference.md#consumers) documents how Cloud uses the
signals. This audit does not inspect deployed dashboards, saved alerts, ingestion services
or customer queries. The checks above describe rollout work, not verified compatibility.

See [the migration table](../../telemetry.md#migrating-telemetry-queries) for the exact key pairs.

## Restored signals and scope

- `gen_ai.client.token.usage` records each nonzero input and output total for LLM and
  realtime responses. Select `gen_ai.token.type` to distinguish the two. Avoid adding
  the histogram sum to the new per-modality counters.
- `lk.user_turn.start_estimated` is true when a realtime transcript opens a turn without
  a reported start time. A known onset or existing speech observation leaves it absent.
- On each SIP link, `agent_session` copies every `sip.*` field to `lk.sip.*`.
  Only `sip.phoneNumber` maps to `lk.pii.sip.phoneNumber`. Later links overwrite
  matching keys. Unlinking preserves the fields until close. Custom headers may
  contain sensitive data. Review them before forwarding traces to third parties.
  The registry lists fixed keys. The inventory also tracks the dynamic prefix.
- The redaction policy recognizes `gen_ai.memory.query.text`, `gen_ai.memory.records`,
  `gen_ai.retrieval.query.text`, `gen_ai.retrieval.documents` and the
  `gen_ai.prompt.variable` prefix on application data. These rules do not create content.
- `lk.agent.state` is an RTC participant attribute. `lk.pii.error` is a log field.
  Neither requires a new span attribute.

## Separate feature work

| Signal on main | Work required before emission |
| --- | --- |
| `decision_model.evaluate`, `decision_fallback_adapter`, `decision_fallback_adapter.recovery`, `lk.decision_audio_duration`, `lk.decision_count`, `lk.decision_error_count` | Implement the decision model and its fallback and recovery paths. Count actual attempts and errors separately from end-of-turn predictions. |
| `delegation`, `lk.delegation_id` | Define the delegated response lifecycle and correlation ID across agent runs. A handoff changes the active agent and cannot supply that lifecycle. |
| `lk.input.delta`, `lk.input.base_span_id`, `lk.input.dropped_from_base` | Agree on payload reconstruction, missing bases and redaction with receivers before changing full conversation inputs. |
| `lk.blocking.cpu_time`, `lk.blocking.gc_time`, `lk.blocking.task` | Collect host CPU time, GC intervals and task identity during the stall. Elapsed time and a sampled thread stack cannot establish these values. |
| `lk.pii.errors` | Restore the corresponding rejection or delegation error lists if those events return. A single error does not establish a list of rejected operations. |
| `lk.amd.category`, `lk.amd.delay`, `lk.amd.reason`, `lk.amd.speech_duration`, `lk.pii.amd.transcript` | The pinned main source declares these names without a producer. Confirm the answering machine detection event and privacy contract before emitting them. |

## Source inventory

| File | How to use it |
| --- | --- |
| [comparison.csv](comparison.csv) | Filter by signal and exact name. The three source columns contain file and line references. A blank column means the scanner did not find the name there. |
| [sites.csv](sites.csv) | Look up individual calls, declarations and references, including log severity and structured fields. |
| [schema.csv](schema.csv) | Check the 2.0 owner, start or end phase, type, required flag and allowed parents. The final column checks whether the key occurs anywhere on main. |
| [log_changes.csv](log_changes.csv) | Review messages, levels and fields changed by this port. Nearby replacements are paired by source order within a file. Confirm ambiguous pairs at their source. |

Run `uv run python docs/internals/telemetry-audit/inventory.py` from the repository root.
The script reads the two pinned commits and the current working tree. It prints the
two source commits and the working tree base. Update `REFS` to compare newer commits.

Python calls use the AST. Rust calls use macro and declaration patterns. The typed schema
comes from [the generated registry](../../../rust/otel/schema.json). The scan includes runtime
constants and declared keys, even where a path may never execute. It excludes standalone
tests, examples and scripts. Inline test code, wrapper functions, dynamically assembled fields,
logging filters, formatting and conditional emission can cause false matches or omissions.
Angle brackets mark unresolved expressions. Log matching compares source templates without
requiring the same logger or severity. A missing match can indicate a rename, a removed plugin,
a new implementation, or an unresolved expression. It does not measure lost traffic.
