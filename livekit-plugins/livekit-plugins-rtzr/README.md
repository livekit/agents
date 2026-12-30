# RTZR plugin for LiveKit Agents

Support for RTZR Streaming STT via WebSocket interface, following the "Streaming STT" guide in the RTZR Developers docs.

- Docs: `https://developers.rtzr.ai/docs/en/`
- Streaming STT: `https://developers.rtzr.ai/docs/en/stt-streaming/`

## Installation

```bash
pip install livekit-plugins-rtzr
```

## Prerequisites

Obtain `client_id` and `client_secret` from the RTZR Developers Console.

Set credentials as environment variables:

```
RTZR_CLIENT_ID=<your_client_id>
RTZR_CLIENT_SECRET=<your_client_secret>
```

Optional endpoint overrides:

```bash
RTZR_API_BASE=https://openapi.vito.ai
RTZR_WEBSOCKET_URL=wss://openapi.vito.ai
```

Without `RTZR_WEBSOCKET_URL`, the WebSocket base is derived from `RTZR_API_BASE`.
Use credentials issued for the selected environment.

## Usage

Use RTZR STT in an `AgentSession` or as a standalone streaming service.

```python
from livekit.agents import AgentSession
from livekit.plugins import rtzr

# Basic usage with env-based credentials
stt = rtzr.STT()

session = AgentSession(
    stt=stt,
    # ... llm, tts, etc.
)
```

The default `AgentSession` requests a final transcript at turn boundaries. When
using a standalone stream, call `flush()` to finish an utterance and keep the
connection open for the next one. If you call `flush()` within 0.5 seconds of a
final transcript and no speech follows it, the stream sends an empty final
transcript in reply, because RTZR does not reply to a finalize request for
speech it already finalized. If the connection drops, audio already sent is not
replayed.

Keyword boosting (`sommers_ko`, or `whisper` with `language="ko"`):

```python
stt = rtzr.STT(
    model="sommers_ko",
    keywords=[
        "키워드",
        ("부스팅", 3.5),
        "키위드:-1.0",
    ],
)
```

Rules:
- Use list entries as `keyword` or `keyword:score`, or use `(keyword, score)` tuples.
- Score must be between -5.0 and 5.0, up to 100 keywords, each <= 20 chars.
- Keywords must be written in Korean pronunciation (Hangul and spaces only); non-Korean input will error.
