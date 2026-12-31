# Review guidelines

## PII-sensitive logs and telemetry

- Report a security issue only when you can identify the sensitive value, trace a reachable
  path from its source to a log or telemetry output, and explain why that output's redaction
  does not protect it. Cite the relevant code. A string's ability to hold arbitrary text is
  not evidence of a leak. Do not flag hypothetical future callers or unused attribute constants.
- Focus on exposure introduced or changed by the PR. Read surrounding code to verify the
  path, including exception formatting, handlers, and redaction processors. Do not report an
  unchanged path unless the PR makes it newly reachable or changes its protection.
- Sensitive data includes speech and transcripts, prompts and instructions, chat context, tool
  arguments and output, DTMF digits, credentials, and provider payload fields that carry this
  content.
- Ordinary diagnostics are not sensitive by default: status codes, counts, timings, model and
  provider labels, code identifiers, callback and task names, source locations, generated
  correlation IDs, and LiveKit identifiers such as room names and participant, avatar, and
  destination identities. Identifiers must not contain PII, so do not flag them in logs. Span
  attributes such as `ATTR_PARTICIPANT_IDENTITY` and `ATTR_ROOM_NAME` keep their `lk.pii.`
  markers; this does not make the same values sensitive in logs. Developer-authored operational
  text, such as a shutdown reason, is not conversation content merely because a developer can
  customize it. Flag these values only when the actual source embeds sensitive data. They may
  appear in messages or untagged fields.
- Sensitive values must not appear in log message bodies, span names, or event names. Use a
  static message and move the value to a structured attribute instead.
- Each structured attribute that can contain a sensitive value must have a key with a whole,
  dot-delimited `pii` segment. Use `lk.pii.<name>` or the matching constant from
  `telemetry/trace_types.py`. Keys such as `lk.chatpii` or `lk.pii_value` are not valid markers.
  Fixed OpenTelemetry names may use the existing explicit handling in `telemetry/pii.py`
  instead. Check that the handling applies to the output and redaction settings in question.
- Apply the marker at every emission path, including logger `extra` fields, span attributes,
  event attributes, tag metadata, nested session data, and provider debug dumps. A protected
  span does not prove that a separate log is protected. Conversely, an attribute without a
  `pii` segment is not a finding when the existing processor explicitly redacts it.

### Exceptions

- `logger.exception`, `exc_info`, `str(e)`, `repr(e)`, and exception chaining are not violations
  on their own. Identify the exception types that can reach the changed path and inspect what
  the actual formatter emits. Standard Python tracebacks do not dump locals or all exception
  attributes. Stack frames and source locations alone are ordinary diagnostics.
- Distinguish connection setup from operations on an established connection. For example,
  an aiohttp handshake error can retain request headers in its representation. A WebSocket
  heartbeat timeout or connection reset does not inherit those headers merely because the
  connection was authenticated. Do not assume every `ClientError` carries request data.
- Storing a response in `APIError.body`, returning an exception to a caller, or retaining a
  cause is not itself a log emission. Follow the concrete exception subclass and downstream
  formatter: some `__str__` or `__repr__` implementations include bodies or causes, while
  others do not. For automatic task logs, verify that the failure is not retrieved or handled.
- When that path exposes sensitive data, redact it at the emission boundary or use a safe
  wrapper that suppresses the sensitive chain (`raise ... from None`). Preserve useful error
  messages and causes when they contain only diagnostics. Do not require type-only logging
  or removal of response bodies and causes without evidence of sensitive output.

```python
# Correct: a numeric status is ordinary diagnostic metadata.
logger.warning("provider request failed", extra={"status_code": status_code})

# Wrong: this event contains transcript and tool content in the message body.
logger.debug(f"received provider event: {event}")

# Wrong: the structured key has no dot-delimited pii segment.
logger.debug("received provider event", extra={"event": event})

# Correct: the redactor can remove the sensitive attribute.
logger.debug("received provider event", extra={"lk.pii.event": event})
```

## Log lines

Log calls in `rust/crates/`, `python/livekit-agents/` and `python/livekit-plugins/` are customer-visible: hosted agents send
them to the developer's LiveKit Cloud dashboard. Write each line for a developer who reads it
there without our code open.

The rule IDs below come from the LiveKit log standard. Cite the ID in each finding, for example
"M1: keep the message constant".

### Scope

- Review only log calls that the PR adds or changes. Do not report a call that the PR does not
  touch.
- Do not review tests, examples, or scripts.
- Read the code around the call before you report it. The correct level and the consequence to
  state depend on what the code does after the call. When a rule does not fit the case, do not
  report it.
- Report a must-fix rule as a bug. Report a should-fix rule as informational.

### The shape of a good line

`<what happened>[; <what happens next>]`. In Python, put values in `extra` and the error in `exc_info`. In Rust, use structured `log` fields and put error text under `(lk_agents_abi::telemetry::spans::common::log_keys::ERROR)`.

```python
logger.warning(
    "failed to connect to Deepgram; retrying",
    extra={"attempt": attempt, "max_attempts": max_attempts},
    exc_info=e,
)
```

Do not use a built-in `LogRecord` attribute, such as `name`, `message`, `args`, `module`, or
`filename`, as a key in `extra`. The log call raises `KeyError` ("Attempt to overwrite 'name' in
LogRecord"), so the line is not logged and the caller gets an exception. Use a more specific key,
such as `model_name`.

### Must fix

| ID | Rule |
|---|---|
| M1 | The message is a constant string. Do not use f-strings, `%` arguments, `.format()`, or `+` in it. Put the values in `extra`. A constant message can be grouped, counted, alerted on, and found with grep. |
| F4 | Pass the error as `exc_info=e`, or call `logger.exception(...)` in an `except` block. Do not put `str(e)` or `{e}` in the message. |
| E1 | Log an error or raise it, not both. Log-and-reraise writes one failure several times, and each line looks like a different problem. The code that handles the error logs it. |
| E2 | Do not swallow an exception silently. An `except` block that drops the error logs it at least at `debug`, with `exc_info`. Expected cancellation, such as `asyncio.CancelledError` during cleanup, is not a finding. |
| L1 | Expected conditions are not errors. A user who hangs up, a connection that closes during shutdown, and cancellation are `info` or `debug`. Customers alert on `error`. |
| V1 | Do not log above `debug` in a per-frame, per-chunk, or per-token path, such as an audio loop or a stream event handler. Count the events and log one summary, or log once. |
| C1 | A `warning` or `error` tells the developer what to do (E3) or what they will notice. For example: "STT stream failed; this turn is not transcribed". |
| C2 | Do not put hostnames, internal service names, or file paths in a `warning` or `error`. Log them at `debug`. |
| S1, S2, S3 | Credentials, conversation content, and provider error text follow the PII section above. |

### Should fix

| ID | Rule |
|---|---|
| M2 | Use plain words. Start in lowercase, except for names such as `Deepgram` or `STT`. Do not end with a period or `!`. Do not start with a level such as `Error:`. Use the past tense for events ("participant disconnected") and `failed to <verb> <object>` for failures. |
| M3 | When it is not obvious, say what happens next: `; retrying`, `; falling back to VAD`, `; closing the session`. |
| M4 | Use names the developer knows: `AgentSession`, option names, and plugin names. Do not use private class names, function names, or tags such as `[GEN]`. |
| M5 | One call is one line. Do not put newlines, tables, or multi-line dumps in the message. |
| F1 | Use one `snake_case` key for one concept. Reuse declared ABI telemetry keys. |
| F3 | Put the unit in the key and log numbers as numbers: `"duration_ms": 1200`, not `"duration": "1.2s"`. |
| F5 | Above `debug`, log the fields that matter, not a whole event, request, or response. |
| F6 | When a check fails, log the expected value and the actual value. |
| E3 | When the developer can fix the cause (configuration, API key, quota, or an unsupported option), add a `hint` field that tells them the fix. A deprecation names the replacement. |
| L2 | A warning that fires in every session is noise. Fix the cause or log it at `info`. |
| L3 | Log a deprecation or a configuration warning once, in `__init__` or behind a flag, not on each call. |
| L4 | Log with the module logger, not `print`. |
| C3 | Customer-visible messages are API, because developers search for them and alert on them. When the PR changes or removes an existing message, the PR description lists the old and the new message. Report a PR that does not. |

```python
# Wrong: dynamic message, error text in the message, no consequence (M1, F4, M3).
logger.error(f"Error processing frame: {e}")

# Correct
logger.error("failed to process frame; dropping it", exc_info=e)

# Wrong: logs per call, no replacement named (L3, E3).
def push_frame(self, frame):
    if self._opts.legacy_mode:
        logger.warning("legacy_mode is deprecated")

# Correct
def __init__(self, opts):
    if opts.legacy_mode:
        logger.warning("'legacy_mode' is deprecated; use 'mode' instead")
```
