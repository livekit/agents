# Meta plugin for LiveKit Agents

Support for Meta [Muse Voice Transcribe](https://dev.meta.ai/docs/speech-to-text) using its [realtime streaming speech-to-text interface](https://dev.meta.ai/docs/api-reference/voice/realtime).

## Installation

```bash
pip install livekit-plugins-meta
```

## Pre-requisites

Set a Meta Model API key in your environment using either variable:

```bash
MODEL_API_KEY=<your_model_api_key>
# Or: META_API_KEY=<your_model_api_key>
```

You can also pass the key directly with `api_key=`. The resolution order is `api_key`, `MODEL_API_KEY`, then `META_API_KEY`.

## Usage

```python
from livekit.agents import AgentSession
from livekit.plugins import meta

session = AgentSession(
    stt=meta.STT(
        keywords=["LiveKit", "Muse"],
        language_bias=["English"],
    ),
    # ... llm, tts, etc.
)
```

The plugin supports streaming recognition with server-side endpointing, cumulative interim transcripts, and mono PCM16 audio at 24 kHz. Connected streams must keep sending real-time PCM, including silence. `keywords` and `language_bias` are static hints applied during the initial handshake and cannot be changed on an active stream. Omit `language_bias` for automatic language detection.

Supported language names are: Arabic, Bengali, Dutch, English, French, German, Hebrew, Hindi, Indonesian, Italian, Japanese, Kannada, Korean, Malay, Mandarin Chinese, Marathi, Polish, Portuguese, Spanish, Tagalog, Tamil, Telugu, Thai, Turkish, and Vietnamese. The per-stream `language=` argument also accepts corresponding language codes and locales, such as `en-US`, `pt-BR`, and `zh-CN`, and maps them to the documented names.

Muse realtime sessions have a maximum duration of 60 minutes. This plugin reports the provider close and does not rotate an active LiveKit speech stream automatically; start a new stream to continue. Batch recognition, diarization, detected-language metadata, and active-stream keyterm updates are not supported.

## Realtime voice (speech-to-speech)

`meta.realtime.RealtimeModel` runs Meta Muse Realtime Voice, a speech-to-speech model. The voice model hears the user, detects turns and speaks its replies, so the `AgentSession` needs no STT, TTS or VAD.

```python
from livekit.agents import Agent, AgentSession, function_tool
from livekit.plugins import meta


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="You are a friendly voice assistant.")

    @function_tool
    async def lookup_weather(self, location: str) -> str:
        """Look up the current weather for a location."""
        return "sunny, 70 degrees"


session = AgentSession(llm=meta.realtime.RealtimeModel())
# await session.start(agent=Assistant(), room=ctx.room)
```

### Through LiveKit Inference

`RealtimeModel.with_livekit_inference()` serves the same session through LiveKit Inference, billed to your LiveKit project, with no Meta key. It takes your LiveKit credentials (`api_key`/`api_secret`, or `LIVEKIT_API_KEY`/`LIVEKIT_API_SECRET`) and every other option, which reaches the server unchanged:

```python
llm = meta.realtime.RealtimeModel.with_livekit_inference(
    turn_detection="native_vad",
    endpointing_delay_ms=800,  # how long the user's silence ends a turn
    delegation="responses",  # or "client", or None
)
```

Without the plugin, `AgentSession(llm="meta/muse-realtime-voice-1.0")` or `inference.RealtimeModel("meta/muse-realtime-voice-1.0")` from `livekit-agents` gives the same session: the Meta client lives in `livekit.agents`, and this package re-exports it. Meta's options are typed on `inference.realtime.meta.RealtimeModel`.

LiveKit Inference bills the voice model by connected time, and RESPONSES delegation by the backend model's tokens.

What the voice model receives besides your instructions:

- **Delegation instructions.** The session's `delegation_instructions` tell the voice model which requests to hand over. With CLIENT delegation the plugin sends them in the server's documented template ("## Delegated Backend Capabilities"), built from your `delegate` tool's description, or from `backend_description=`. With RESPONSES delegation it sends none, since the server writes them from the tools. `delegation_instructions=` sends your own text in either mode. Your instructions go out unchanged.
- **Default instructions.** A session always carries instructions, so an agent without any gets a short default ("You are a helpful, friendly voice assistant. Keep replies brief and natural."). Give the agent instructions to replace it.

It uses the same key as the STT plugin (`api_key`, then `MODEL_API_KEY`, then `META_API_KEY`), sent on its own, with no `Bearer` prefix, as the handshake's `authorization.access_token`; `access_token=` sends a token verbatim instead. `url=` defaults to `wss://api.meta.ai/v1/voice/realtime` and must use `wss://`, except `ws://` to `localhost` for local testing. Each connection adds a `session_id` to the URL and logs it at debug level, under `livekit.agents`; quote it in a bug report to Meta.

- **Session settings.** The session's handshake fixes its instructions, tools and history; there is no mid-session update. The plugin connects once the agent has configured the session, and a later change of instructions or tools reconnects with the conversation carried over, once any reply in progress has ended. A delegation still running is lost in that reconnection. Sessions last up to 60 minutes and continue the same way.
- **Turns.** By default the server detects turns (`turn_detection="native_vad"`, with `endpointing_delay_ms` of 200, 400, 600, 800 or 1000). When the `AgentSession` detects turns client-side, the session switches to manual endpointing and `commit_audio()` ends each turn. A turn is committed only once the server has heard speech in it: releasing push-to-talk without speaking sends nothing and gets no reply, because the server fails the session on a commit with no open turn. Interruptions cancel the reply, and the server trims it itself. In either mode the server stops a reply as soon as the user starts speaking, so a speech that disallows interruptions can still be cut short.
- **Tools.** The voice model doesn't call functions; it delegates. By default (`delegation="auto"`) agent tools go to the server's delegation backend (RESPONSES delegation), a model that calls them, gets their results and lets the voice model speak the answer. An agent whose only tool is named `delegate` uses CLIENT delegation instead: your `delegate(request: str)` tool receives the user's last transcript and returns the answer. `delegation="responses"`, `"client"` or `None` forces a mode. The backend model runs on your API key, so the key needs access to it: the server's default model, or the one `responses_model` names. `web_search=True` (or `meta.realtime.WebSearch()` in the agent's tools) lets the backend answer from the web with the server's built-in `web_search` tool; it searches on its own, with no tool calls to the agent. It needs RESPONSES delegation, and with `delegation="auto"` turns it on even for an agent with no tools.
- **Usage.** Each voice reply reports `RealtimeModelMetrics` under `muse-realtime-voice-1.0` with only `total_tokens`, the one count Muse sends for it, so session usage shows no voice-model tokens. Each backend step reports `LLMMetrics` under the backend's model (from `session.created`, e.g. `muse-spark-1.3`) with input, cached, output and reasoning tokens. The backend bills separately, as Responses API usage on your key.
- **Chat context.** The history goes to the server in the session's handshake, including a user turn still waiting for a reply. The delegation backend answers only a user turn that is new in the session, so a restored turn can't be delegated: if the voice model tries, the server refuses the delegation and the voice model says it couldn't complete the request. The server takes no user or assistant text items, so messages added to or removed from the chat context mid-session stay local until the next reconnection, which preseeds the history from the chat context.
- **Typed input.** The voice model takes the user's turns as speech. `generate_reply(user_input=...)`, which LiveKit also uses for room text chat, fails with a `RealtimeError` once the session is connected, and the session carries on; the typed message stays in the chat context.
- **Text limits.** The server limits each text item to 1,024 tokens, instructions to 16,384, delegation instructions to 4,096 and the preseeded history to 8,192, counted with the voice model's tokenizer. The plugin estimates tokens on the high side (three English characters, or one character of other scripts, to a token): it cuts a longer `delegate` result or `generate_reply` instructions with a warning, refuses longer instructions or delegation instructions, and keeps the history's most recent turns that fit.
- **Replies.** `response.create` takes no parameters, so `generate_reply(instructions=...)` adds a developer instruction, which persists across turns. With RESPONSES delegation the backend reads it as a task too, and writes the whole answer the voice model speaks: instructions that combine a greeting with a tool call (greet, then look up the weather) can get the greeting repeated with the result, if the user cut the first one short. A bare `generate_reply()` adds a short developer instruction too when the conversation is empty (a greeting) or ends with the voice model's own turn (to continue), since the server needs new context before it replies. A reply requested while the voice model is speaking waits for the current one to finish.
- **Voices and audio.** `voice` takes a voice ID from the voice list in Meta's docs, such as `rain`; leave it unset for the server's default voice. The server refuses an unknown ID when the session starts, with an error that names `session.audio.output.voice` and lists the valid voices. Audio is mono PCM16 at 24 kHz both ways. The server drops a connection that receives nothing for a while, so when no input audio has been sent for 30 seconds (a muted microphone, push-to-talk between turns), the plugin streams silence until input resumes.

An interrupted reply is trimmed on the server, and `truncate()` trims the plugin's own copy, which a reconnection preseeds, to what the user heard. Video and image input, typed user turns and per-reply tool choice are not supported. The voice model speaks English, French, German, Spanish, Portuguese, Italian, Mandarin, Japanese, Korean, Hindi and Malay. `language` (a code or a name, such as `es`, `pt-BR` or `japanese`) sets the language it replies in: the handshake has no language field, so it is added to the instructions as a line telling the model to respond only in that language. `update_options(language=...)` changes it, reconnecting open sessions with the conversation preseeded.
