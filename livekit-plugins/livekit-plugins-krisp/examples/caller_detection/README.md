# Krisp AI Caller Detection connector for LiveKit

The connector tells you whether the person calling your voice bot is a synthetic voice. It joins
the call as a hidden participant, streams the caller's audio to the Krisp AI Caller Detection
API, publishes one result, and leaves.

It doesn't apply a threshold and doesn't act on the call. Your bot or platform receives the
result and decides what to do: drop the call, move it to a cheaper model, or carry on.

> **Status: built, not yet run on a live call.** The detection client is covered by unit tests
> and was run over a real WebSocket against a local stand-in for the API. The connector and the
> demo bot have not yet been run in a LiveKit room or against the real API. See
> [What still needs validating](#what-still-needs-validating).

## What is in this folder

| File | What it is |
|---|---|
| `connector.py` | The connector: a LiveKit agent with no voice session |
| `demo_bot.py` | A sample voice bot that reads the result and drops the call or switches model |
| `Dockerfile` | Container for the connector |
| `.env.example` | All settings, with comments |
| `dispatch-rule.example.json` | SIP dispatch rule that starts the bot and the connector together |
| `PLAN.md` | The development plan, with what is done and what is open |

The detection logic itself is `AICallerDetector` in the plugin
(`livekit/plugins/krisp/caller_detection.py`). The connector is the part that knows about rooms.

## How it works

1. A call comes in. The SIP dispatch rule starts your bot and the connector in the same room.
2. The connector joins hidden, publishes no audio, and subscribes only to the SIP caller's audio.
   The bot's audio never reaches it.
3. It streams 16 kHz mono audio to the API in real time, filling any gap with silence.
4. The API usually decides within a few seconds of caller speech. The connector forces a result
   30 s after the first audio if no verdict has arrived.
5. The connector publishes the result and leaves the room.

If anything fails, the result is `unknown` with a reason. The call is never blocked.

## Setup

You need a LiveKit project with a SIP trunk and phone number, a Krisp API key for AI Caller
Detection, and Python 3.10 or later.

1. Install. `AICallerDetector` isn't in a released plugin yet, so install the plugin from this
   repository:

   ```bash
   pip install -r requirements.txt
   pip install ../..          # livekit-plugins-krisp, from this repository
   ```

2. Copy `.env.example` to `.env` and fill in `LIVEKIT_URL`, `LIVEKIT_API_KEY`,
   `LIVEKIT_API_SECRET` and `KRISP_API_KEY`.

3. Start the connector and, for the demo, the bot:

   ```bash
   python connector.py dev
   python demo_bot.py dev
   ```

4. Create a dispatch rule that names both agents. `dispatch-rule.example.json` is a starting
   point; check its shape against the current
   [LiveKit dispatch rule docs](https://docs.livekit.io/sip/dispatch-rule/):

   ```bash
   lk sip dispatch create dispatch-rule.example.json
   ```

5. Call the number. The connector logs `caller detection result`, and the bot logs
   `caller detection result received` with the action it took.

To try it without a phone number, set `KRISP_AICD_CALLER_KINDS=sip,standard` and join the room
from a browser. The connector then treats a browser participant as the caller.

### Container

Build from the repository root:

```bash
docker build -f livekit-plugins/livekit-plugins-krisp/examples/caller_detection/Dockerfile \
  -t krisp-caller-detection .
docker run --env-file .env krisp-caller-detection
```

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` | required | The LiveKit project the connector runs in |
| `KRISP_API_KEY` | required | Krisp project API key. It stays on this server |
| `KRISP_AICD_URL` | `wss://streaming.krisp.ai/vs/aicd` | API endpoint, for a regional or staging deployment |
| `KRISP_AICD_AGENT_NAME` | `krisp-caller-detection` | Agent name used in the dispatch rule |
| `KRISP_AICD_CALLER_KINDS` | `sip` | Participant kinds treated as the caller: `sip`, `standard` |
| `KRISP_AICD_CALLER_JOIN_TIMEOUT` | `60` | Seconds to wait for the caller before leaving |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | not set | OTLP/HTTP collector. Nothing is exported when it isn't set |
| `OTEL_EXPORTER_OTLP_HEADERS` | not set | Headers for the collector, for example an auth token |
| `OTEL_SERVICE_NAME` | `krisp-caller-detection` | Service name on exported spans |

Demo bot only: `SYNTHETIC_THRESHOLD` (default `0.8`), `ON_SYNTHETIC` (`downgrade` or `drop`),
`DEMO_BOT_PRIMARY_LLM`, `DEMO_BOT_CHEAP_LLM`.

## The result

One result per call, with the same fields in the data message and in OpenTelemetry.

| Field | Meaning |
|---|---|
| `verdict` | `human`, `uncertain`, `suspicious`, `synthetic` or `unknown` |
| `synthetic_score` | 0 to 1, the likelihood that the voice is synthetic. `null` when the verdict is `unknown` |
| `reason` | Why the session ended. See below |
| `speech_ms` | How much caller speech was checked |
| `audio_ms` | How much audio the API received |
| `request_id` | The API's session ID. Give it to Krisp support to find a session |
| `room` | The LiveKit room name |

Apply your threshold to `synthetic_score`. A `null` score means there was no verdict; treat it as
"no information", not as "human".

The score is derived from the API's `confidence`, which means "human" for a `human` verdict and
"synthetic" for the others. The connector reports `1 - confidence` for `human` and `confidence`
otherwise. This is an approximation until the API returns one synthetic score.

**Reasons**

| `reason` | Meaning |
|---|---|
| `screening_complete` | Normal end. The verdict is final |
| `end_of_audio` | The caller left before screening finished. The verdict is the one reached so far |
| `timeout` | No final verdict in time, for example a caller who never spoke |
| `detector_unavailable` | The API could not run detection |
| `connect_failed`, `connection_lost` | The API was unreachable, after one retry |
| `not_configured` | `KRISP_API_KEY` is not set |
| an API error code, such as `invalid_api_key` or `concurrency_limit_exceeded` | The API refused the session |

### Data message

Sent once, reliably, on topic `krisp.caller_detection`, as JSON:

```json
{
  "verdict": "synthetic",
  "synthetic_score": 0.9696,
  "reason": "screening_complete",
  "speech_ms": 3880,
  "audio_ms": 4100,
  "request_id": "9f2c4e1a-7b3d-4c8e-a1f0-2d6b5e8c9a14",
  "room": "call-_+15550100_abc123"
}
```

Reading it in a Python agent:

```python
from livekit.plugins import krisp

def on_data(packet):
    if packet.topic == "krisp.caller_detection":
        result = krisp.CallerDetectionResult.from_dict(json.loads(packet.data))

ctx.room.on("data_received", on_data)   # register before the session starts
```

A data message isn't replayed. A participant that joins after it was sent doesn't receive it.

### OpenTelemetry

When `OTEL_EXPORTER_OTLP_ENDPOINT` is set, the connector exports one span per call named
`krisp.caller_detection`, covering the time from the start of screening to the result. The span
carries one event, `krisp.caller_detection.result`. Both have these attributes:

| Attribute | Type |
|---|---|
| `krisp.caller_detection.verdict` | string |
| `krisp.caller_detection.synthetic_score` | double; absent when the verdict is `unknown` |
| `krisp.caller_detection.reason` | string |
| `krisp.caller_detection.speech_ms` | int |
| `krisp.caller_detection.audio_ms` | int |
| `krisp.caller_detection.request_id` | string; absent if no session started |
| `krisp.caller_detection.mode` | string, `screening` |
| `livekit.room.name` | string |

## Privacy

- No audio is stored. It goes from LiveKit to the Krisp API and nowhere else.
- The connector never logs, exports or sends the SIP participant's identity or `sip.*`
  attributes, which can contain the caller's phone number. The call is identified by room name.
  If your room names contain phone numbers, as the default individual dispatch rule's do, choose
  a room prefix scheme that doesn't.
- The Krisp API key stays on the server that runs the connector.

## What still needs validating

These need a LiveKit project, a phone number and an API key, which weren't available when this
was written.

| Check | Why it matters |
|---|---|
| A hidden agent can publish a data message that the bot receives | Result delivery depends on it. If it can't, the connector has to join visible |
| A SIP call gives clean caller-only audio at 16 kHz | Detection quality depends on it |
| The real API accepts the session and returns a verdict | The client has only been run against a stand-in |
| Silence inserted while the sender waits for audio is rare on a real call | The sender keeps a 40 ms cushion. Network jitter above that adds short silent gaps |
| The bot receives the result when it joins late | Data messages aren't replayed |
| Both demo actions work on a live call | `drop` deletes the room; `downgrade` switches the session's model |
| The Docker image builds and runs | Docker wasn't available to test the build |
| 20 calls in a row end with a result or a clear reason | The plan's bar for the connector |
