# Trelis plugin for LiveKit Agents

Official LiveKit Agents plugin for **[Trelis Speech API](https://trelis.com/api/)** (`https://api.trelis.com`), providing Streaming STT, Streaming TTS, Conversational LLM configuration, and the unified Realtime Voice Agent with strict Zero Data Retention.

> Get an API key with instant no-card sandbox credits at **[console.trelis.com](https://console.trelis.com)**. Live rate card: [api.trelis.com/v1/pricing](https://api.trelis.com/v1/pricing).

## Installation

```bash
pip install "livekit-agents[trelis]"
export TRELIS_API_KEY="tk_live_..."
```

Or install the plugin package directly:

```bash
pip install livekit-plugins-trelis
```

For Conversational Gemma (`trelis.create_llm()`), also install `livekit-plugins-openai`:

```bash
pip install "livekit-agents[openai]"
```

## Streaming STT

`trelis.STT` inherits `livekit.agents.stt.STT` and streams 16 kHz mono PCM16 over `wss://api.trelis.com/v1/audio/transcriptions/stream`, with synchronous `recognize()` support via `POST /v1/audio/transcriptions`.

```python
from livekit.plugins import trelis

# Single-speaker 480 ms causal streaming ASR with native turn detection
stt = trelis.STT(
    model="streaming-transcription",  # latest: streaming-transcription-1
    language="en",
    turn_detection="auto",
    include_fillers=False,
)

# Multi-speaker diarized streaming ASR
multispeaker_stt = trelis.STT(
    model="streaming-multispeaker-transcription",  # latest: streaming-multispeaker-transcription-1
    mode="verbatim",
)
```

### Features

- Always-warm 480 ms causal streaming across 20 core languages (46 hosted including Irish `ga`) via `streaming-transcription` (latest `streaming-transcription-1`).
- Native turn-lifecycle mapping (`turn.start` to `START_OF_SPEECH`, `turn.update` to `INTERIM_TRANSCRIPT`, `turn.eager_end` to `PREFLIGHT_TRANSCRIPT`, `turn.end` to `FINAL_TRANSCRIPT` + `END_OF_SPEECH`).
- Live multi-speaker diarization with `streaming-multispeaker-transcription` (latest `streaming-multispeaker-transcription-1`).
- Strict Zero Data Retention (synchronous and streaming traffic runs in memory with zero training).

## Streaming TTS

`trelis.TTS` inherits `livekit.agents.tts.TTS` and streams audio frames over chunked HTTP from `POST /v1/audio/speech` with automatic model-aware sample rates:

- `streaming-text-to-speech-en` (latest `streaming-text-to-speech-1-en`, aliases `streaming-tts-en`, `tts-en`, `tts-en-1`): `24000` Hz mono PCM16, built-in English voices (`aoife`, `conor`, `claire`, `hannah`, `oliver`, `maya`, `ethan`, `arjun`, or `default`).
- `tts` (latest `tts-1`, aliases `multilingual-eu-tts`, `text-to-speech`, `text-to-speech-1`): `48000` Hz mono PCM16 across European languages (`en`, `fr`, `es`, `de`, `it`, `pt`, `nl`).
- `tts-egyptian` (latest `tts-egyptian-1`, aliases `egyptian-arabic-tts`, `text-to-speech-egyptian`): `48000` Hz mono PCM16 for Egyptian Arabic.

```python
from livekit.plugins import trelis

tts = trelis.TTS(
    model="streaming-text-to-speech-en",
    voice="aoife",
)
```

## Conversational Gemma LLM

`trelis.create_llm()` configures `livekit.plugins.openai.LLM` against `https://api.trelis.com/v1` with `gemma-4-e4b-conversational`:

```python
from livekit.plugins import trelis

llm = trelis.create_llm(model="gemma-4-e4b-conversational", temperature=0.7)
```

## Running the STT + LLM + TTS Example

See [`examples/stt_tts_agent.py`](https://github.com/TrelisResearch/trelis-sdk/blob/main/plugins/livekit-plugins-trelis/examples/stt_tts_agent.py) for a complete runnable voice agent combining `trelis.STT`, `trelis.create_llm()`, and `trelis.TTS`.

## Voice Agent (preview)

> This is a preview (`cascade`, latest `cascade-1`), in English only. The [voice agent guide](https://trelis.com/api/voice-agent/) has the price, the voices and the data terms.

`trelis.realtime.RealtimeModel` targets `model="cascade"` and exposes a whole voice agent in one model: it listens, decides when the caller has finished, answers, calls your tools and speaks. It stops as soon as the caller interrupts. It replaces the STT, LLM and TTS, and it needs no turn detection. Leave `vad` unset too, because a second detector holds back the agent's voice.

```python
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    cli,
    function_tool,
)
from livekit.plugins import trelis


class Support(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You answer questions about orders. Be brief.")

    @function_tool
    async def find_order(self, context: RunContext, order_id: str) -> dict:
        """Look up an order."""
        return {"status": "shipped", "arrives": "Thursday"}


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        llm=trelis.realtime.RealtimeModel(  # Reads TRELIS_API_KEY.
            voice="maya",
            greeting="Hello, this is the shop's AI assistant. How can I help?",
        ),
    )
    await session.start(agent=Support(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
```

Without a greeting the agent waits for the caller. `session.generate_reply(instructions=...)` makes it speak at any time. `session.say()` needs a separate TTS. An agent handoff opens a new call that carries the conversation over.

LiveKit ignores the caller for the first 3 seconds of the agent's speech while echo cancellation settles. On phone lines, pass `aec_warmup_duration=None` to `AgentSession` so that callers can interrupt the greeting.

### Limits

- The caller's side must cancel echo, as browsers and phones do. Otherwise the agent can hear itself and stop.
- Interruptions pause server-side audio delivery as soon as clear speech is detected, so only the ~0.24 s already buffered in the room plays out before silence or seamless resumption after a brief acknowledgement. `playback_hold` is intentionally left off because LiveKit interruptions discard queued audio rather than pausing and resuming it.
- Instructions and tools are fixed once a call has started.
- A tool has 30 seconds to answer. If it takes longer, the agent tells the caller it cannot confirm the outcome yet instead of retrying; a result arriving later updates the next reply without the agent speaking up unprompted. Anything past 32,768 characters is cut.
- Capacity is limited. If all places are taken, the plugin tries three times within a few seconds, then reports an error with the code `backend_unavailable`.
- A dropped connection ends the call with an error. It does not reconnect.

## Documentation & Support

- Streaming ASR specs & benchmarks: https://trelis.com/api/streaming-asr/
- Full API & pricing: https://trelis.com/api/
- Source & issues: https://github.com/TrelisResearch/trelis-sdk
- Maintained by Trelis LTD.
