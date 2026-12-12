# LiveKit Plugins: Sophon-Realtime

Realtime voice AI with [Sophon-Realtime](https://github.com/adventists-ai/sophon-realtime), an open-weights (Apache-2.0), **self-hosted, full-duplex** speech-to-speech model family. It listens while it talks, decides on its own when the user has finished, and answers in an expressive voice. You run the model on your own GPU; nothing is sent to a third-party API.

See [https://docs.livekit.io/agents/models/realtime/sophon/](https://docs.livekit.io/agents/models/realtime/sophon/) for more information.

## Installation

```bash
uv add livekit-plugins-sophon
```

## Run the model

Sophon-Realtime runs on your own server: the 32B builds on one 80 GB GPU, the 4B builds on one 24–32 GB GPU. Start an engine, then the Live gateway that LiveKit connects to:

```bash
pip install "sophon-realtime[trt]" && sophon-realtime serve --port 8000
git clone https://github.com/adventists-ai/sophon-realtime && cd sophon-realtime/live
BUILD=tag PORT=8000 LIVE_PORT=8780 bash start_live.sh
```

**Sophon-Realtime v2** (29B, thinks while it talks; one 80 GB GPU, or one 32 GB GPU with the 4-bit build) ships its own launcher. `--live` starts the Live gateway on port + 3:

```bash
huggingface-cli download adventists-ai/Sophon-Realtime-v2-29B --local-dir Sophon-Realtime-v2-29B
cd Sophon-Realtime-v2-29B && ./serve.sh --gpu 0 --port 8000 --live   # Live gateway: http://HOST:8003/v1
```

See the [Sophon-Realtime README](https://github.com/adventists-ai/sophon-realtime) for builds and hardware.

## Usage

```python
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession
from livekit.plugins import sophon

server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext):
    session = AgentSession(llm=sophon.RealtimeModel(base_url="http://localhost:8780/v1"))
    await session.start(
        room=ctx.room,
        agent=Agent(instructions="You are Nova, a friendly voice assistant. Keep replies short."),
    )


if __name__ == "__main__":
    agents.cli.run_app(server)
```

The gateway serves plain HTTP. When the agent and the model run on different machines, put the gateway behind HTTPS (for example a reverse proxy with TLS) and use `https://…`, so speech is not sent unencrypted.

`base_url` can also come from `SOPHON_BASE_URL`, and the key from `SOPHON_API_KEY` (needed only if the gateway was started with `SOPHON_LIVE_REALTIME_KEYS_FILE`).

| Parameter | Default | Notes |
|---|---|---|
| `base_url` | `SOPHON_BASE_URL` | The Live gateway (`http://HOST:LIVE_PORT/v1`), not the engine port |
| `api_key` | `SOPHON_API_KEY`, or any value | |
| `model` | `sophon-realtime` | |
| `voice` | `chelsie` | A built-in voice, or a voice cloned on the server |

Other options (`http_session`, `conn_options`, `max_session_duration`, tools via `@function_tool`) work as with the OpenAI realtime plugin.

### GPT-Live protocol (client delegation)

`sophon.LiveModel(base_url=...)` speaks the GPT-Live protocol: the model keeps talking and hands lookups and actions to your application as `delegation_created` events, which you answer with `append_commentary`.

## Notes

- **Turn-taking is server-side.** Do not add a VAD or turn detector; the model hears the user while it speaks, so it can be interrupted.
- **Function calling** works with v2 and the 32B builds. The 4B builds do not call tools.
- Transcripts can contain sound tags such as `[laughter]`; they are performed, not read out.
