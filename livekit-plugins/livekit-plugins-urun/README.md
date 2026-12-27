# LiveKit Plugins: uRun

Realtime voice and streaming speech-to-text for LiveKit Agents, served by [uRun](https://urun.sh/).

This integration is developed and maintained by the uRun team.

- `urun.RealtimeModel` runs the whole conversation, speech recognition, the language model and speech synthesis, in one uRun session over one WebSocket. The session detects the end of each user turn itself, so the `AgentSession` needs no VAD, STT, TTS or turn detector.
- `urun.STT` streams speech-to-text for a pipeline that assembles its own LLM and TTS.

See the [uRun LiveKit guide](https://docs.urun.sh/docs/voice/integrate-with-livekit) for more information.

## Installation

```bash
uv add livekit-plugins-urun
```

## Prerequisites

Create an API key in the [uRun console](https://console.urun.sh/settings/api-keys) and set it as `URUN_API_KEY`, or pass `api_key` to `RealtimeModel` or `STT`.

## Usage

### Realtime model

```python
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli, function_tool
from livekit.plugins import urun


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a friendly voice assistant. Keep replies short.")

    @function_tool
    async def get_weather(self, city: str) -> str:
        """Look up the weather in a city.

        Args:
            city: The city to look up.
        """
        return f"It is sunny in {city}."


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    # the server tells the agent's own echo from the user's speech, so LiveKit's
    # AEC warm-up would only keep the user from being heard during the first reply
    session = AgentSession(llm=urun.RealtimeModel(), aec_warmup_duration=None)
    await session.start(agent=Assistant(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
```

The agent's instructions and function tools are sent to the session. When the model calls a tool, LiveKit runs the function and the model speaks the result. When the user speaks over a reply, the server cancels the reply and LiveKit stops its playout. Typed user input, such as room text chat or `generate_reply(user_input=...)`, reaches the model as a turn it answers like speech.

#### Speaking first

The model starts no conversation on its own, and a `generate_reply()` call without `user_input` is refused. To have the agent speak first, add a user message to the chat context when it enters; the model answers it as a turn:

```python
class Greeter(Agent):
    async def on_enter(self) -> None:
        chat_ctx = self.chat_ctx.copy()
        chat_ctx.add_message(role="user", content="Greet the user.")
        await self.update_chat_ctx(chat_ctx)
```

The message stays in the chat history as a user message. Passing it in the `chat_ctx` an agent is created with does not send it.

### Speech-to-text

```python
from livekit.agents import AgentSession, inference
from livekit.plugins import silero, urun

session = AgentSession(
    stt=urun.STT(),
    llm=inference.LLM("openai/gpt-4.1-mini"),
    tts=inference.TTS("cartesia/sonic-3"),
    vad=silero.VAD.load(),
)
```

The transcription session has no turn detection of its own. When the `AgentSession` detects the end of a user turn it flushes the stream, and `STT` commits the turn for transcription. Interim transcripts stream while the user speaks.

## Configuration

`RealtimeModel`:

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | `str` | `"voice-agent"` | The uRun voice model |
| `api_key` | `str` | `URUN_API_KEY` | uRun API key |
| `base_url` | `str` | `https://inference.urun.sh/v1` | HTTP API root; the WebSocket URL is derived from it |
| `http_session` | `aiohttp.ClientSession` | the job's session | Session used to connect |
| `conn_options` | `APIConnectOptions` | LiveKit defaults | Connect timeout and retries |

`STT`:

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | `str` | `"nemotron-3.5-asr:fp16"` | The uRun transcription model |
| `api_key` | `str` | `URUN_API_KEY` | uRun API key |
| `base_url` | `str` | `https://inference.urun.sh/v1` | HTTP API root; the WebSocket URL is derived from it |
| `language` | `str` | `"en"` | Language of the speech; `stream(language=...)` overrides it |
| `http_session` | `aiohttp.ClientSession` | the job's session | Session used to connect |

## Limitations

- Both sessions take 24 kHz mono PCM16; input audio is resampled to that rate and multichannel input is mixed down to mono.
- `RealtimeModel` doesn't speak first by itself (see [Speaking first](#speaking-first)). The model ends a user turn after 500 ms of silence, and server-side turn detection can't be turned off.
- `RealtimeModel.interrupt()` and `truncate()` send nothing to the server, which cancels and truncates replies itself, and `commit_audio()` is ignored because the server commits turns. When the user cuts a reply short, the chat history can end at the last text streamed before the cut, while the model's transcript of the reply may hold words that were never played.
- `RealtimeModel` sends `tool_choice` only as `auto` or `none`, and does not support manual function calls.
- `RealtimeModel` takes no per-reply instructions: `generate_reply(instructions=...)` fails with `RealtimeError`.
- The session keeps its own conversation. The chat history an agent starts with is not sent to it, and every new user message added to the chat context is a turn the model answers.
- A new session can wait in a queue for capacity before it starts. The server buffers the audio sent while the session waits, up to a bounded backlog, and the session hears it once it starts.
- `STT` supports streaming only; `recognize()` raises `NotImplementedError`.
