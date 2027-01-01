# LiveKit Plugins: Phonic

Realtime voice AI integration for [Phonic](https://phonic.ai/) with LiveKit Agents.

## Installation

```bash
uv add livekit-plugins-phonic
```

## Usage

```python
import asyncio
import logging

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    cli,
    function_tool,
)
from livekit.plugins.phonic.realtime import RealtimeModel

logger = logging.getLogger("phonic-agent")

load_dotenv()


class MyAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="You are a helpful voice AI assistant named Sabrina.",
            llm=RealtimeModel(
                voice="sabrina",
                audio_speed=1.2,
            ),
        )

    @function_tool(
        description="Toggle a light on or off. Available lights are A05, A06, A07, and A08."
    )
    async def toggle_light(self, light_id: str, state: str) -> str:
        """Called when the user asks to toggle a light on or off.

        Args:
            light_id: The ID of the light to toggle
            state: Whether to turn the light on or off, e.g., 'on', 'off'
        """
        logger.info(f"Turning {state} light {light_id}")
        await asyncio.sleep(1.0)
        return f"Light {light_id} turned {state}"


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    session = AgentSession()
    await session.start(agent=MyAgent(), room=ctx.room)
    await session.generate_reply(
        instructions="Greet the user, asking about their day.",
    )


if __name__ == "__main__":
    cli.run_app(server)
```

### Reusing tools with Phonic Responses

Convert an existing LiveKit `ToolContext` into the schema-only definitions
accepted by Phonic's Responses API:

```python
from livekit.plugins.phonic.realtime import to_phonic_tool_definitions

tool_definitions = to_phonic_tool_definitions(tool_context)
```

The executable functions remain in the `ToolContext`; only their names,
descriptions, and parameter schemas are returned.

## Configuration

Set the `PHONIC_API_KEY` environment variable, or pass `api_key` directly to `RealtimeModel`. All other options are optional.

| Option | Type | Description |
| --- | --- | --- |
| `api_key` | `str` | Phonic API key. Falls back to `PHONIC_API_KEY` environment variable |
| `phonic_agent` | `str` | Phonic agent name. Options set explicitly here override agent settings |
| `voice` | `str` | Voice ID — see [available voices](https://docs.phonic.ai/docs/build/agents/voices) |
| `welcome_message` | `str` | Message the agent says when the conversation starts. Ignored when `generate_welcome_message` is True |
| `generate_welcome_message` | `bool` | Auto-generate the welcome message (ignores `welcome_message`) |
| `project` | `str` | Project name (default: `main`) |
| `default_language` | `str` | ISO 639-1 default language for recognition and speech |
| `additional_languages` | `list[str]` | Further ISO 639-1 codes (must not repeat `default_language`) |
| `multilingual_mode` | `"auto"` \| `"request"` | Per-utterance language detection vs. change on user request (recommended: `request`) |
| `audio_speed` | `float` | Audio playback speed |
| `phonic_tools` | `list[str]` | Names of Phonic-side tools available to the assistant: [Webhook tools](https://docs.phonic.ai/docs/using-tools/tools_overview#webhook-tools) and [built-in tools](#built-in-tools) (`choose_not_to_respond`, `keypad_input`, `natural_conversation_ending`) |
| `boosted_keywords` | `list[str]` | Keywords to boost in speech recognition |
| `min_words_to_interrupt` | `int` | Minimum number of user words required to interrupt the assistant |
| `generate_no_input_poke_text` | `bool` | Auto-generate poke text when user is silent |
| `no_input_poke_sec` | `float` | Seconds of silence before sending poke message |
| `no_input_poke_text` | `str` | Poke message text (ignored when `generate_no_input_poke_text` is True) |
| `no_input_end_conversation_sec` | `float` | Seconds of silence before ending conversation |
| `websocket_timeout_sec` | `int` | Seconds of inactivity before the Phonic websocket is closed |
| `intelligence_level` | `"standard"` \| `"high"` | Model intelligence level |
| `model` | `str` | Phonic model to use, e.g. `phonic-0.5`, `phonic-1` or `phonic-1.1` (defaults to the Phonic agent's model, or to Phonic's default model without one) |
| `phonic_model` | `str` | Deprecated, use `model`. Still works, but is ignored when `model` is also set |
| `is_welcome_message_interruptible` | `bool` | When False, the welcome message cannot be interrupted |
| `vad_prebuffer_duration_ms` | `int` | Voice-activity-detection prebuffer duration (ms) |
| `vad_min_speech_duration_ms` | `int` | Minimum speech duration for VAD (ms) |
| `vad_min_silence_duration_ms` | `int` | Minimum silence duration for VAD (ms) |
| `vad_threshold` | `float` | Voice-activity-detection threshold |
| `enable_assistant_backchannel` | `bool` | When True, the assistant backchannels (e.g. "mm-hmm") while the user speaks |
| `assistant_backchannel_aggressiveness` | `float` | How aggressively the assistant backchannels (needs `enable_assistant_backchannel`) |
| `pronunciation_dictionary` | `list[PronunciationEntry]` | `{ word, pronunciation }` entries; words must be unique |
| `template_variables` | `dict[str, str]` | Variables substituted into the system prompt and welcome message |
| `enable_redaction` | `bool` | Redact PII/PHI from transcripts and bleep it from audio after the conversation |
| `enable_watermarking` | `bool` | Embed an inaudible provenance watermark in generated audio. Adds a very small amount of latency |
| `mcp_servers` | `list[str]` | Names of pre-configured MCP servers to make available (must be unique) |
| `observability_integrations` | `list["braintrust"]` | Observability integrations to forward traces to |
| `configuration_endpoint` | `ConfigurationEndpoint` \| `None` | Endpoint the agent calls to fetch per-conversation configuration |
| `additional_params` | `dict[str, Any]` | Additional runtime parameters forwarded to Phonic |
| `external_id` | `str` | Your own identifier for the conversation, stored on the Phonic conversation |
| `data_retention_policy` | `dict` | Zero data retention, or when transcripts and audio are deleted (see [Data retention and external storage](#data-retention-and-external-storage)) |
| `external_storage_policy` | `str` \| `None` | Name of an external storage policy that receives the transcript and audio. Requires zero data retention (see [Data retention and external storage](#data-retention-and-external-storage)) |
| `input_format` | `str` | Format of the audio sent to Phonic: `pcm_44100`, `pcm_24000` (default), `pcm_16000`, `pcm_8000` or `mulaw_8000`. Fixed for the conversation (see [Audio formats](#audio-formats)) |
| `output_format` | `str` | Format of the audio received from Phonic, one of the same values (default: `pcm_24000`). Fixed for the conversation |
| `configs_for_tools` | `list[PhonicToolConfig]` | Per-tool behavior overrides (see [Per-tool configuration](#per-tool-configuration)) |
| `modalities` | `list["text" \| "audio"]` | `["text", "audio"]` (default) for voice, or `["text"]` for a text conversation: typed user turns in, text replies out, no audio. Start the session with room audio off: `room_options=room_io.RoomOptions(audio_input=False, audio_output=False)` |

### Audio formats

`input_format` and `output_format` set the audio exchanged with Phonic. They are independent of the room's audio settings: the plugin resamples input to `input_format`, and the session resamples output to the room's sample rate, so any combination works. Set the room's sample rates to match the Phonic formats to skip that resampling. For example, with G.711 mu-law at 8 kHz:

```python
model = RealtimeModel(input_format="mulaw_8000", output_format="mulaw_8000")
session = AgentSession(llm=model)
await session.start(
    agent=agent,
    room=ctx.room,
    room_options=room_io.RoomOptions(
        audio_input=room_io.AudioInputOptions(sample_rate=8000),
        audio_output=room_io.AudioOutputOptions(sample_rate=8000),
    ),
)
```

Calls through LiveKit SIP are already converted to the carrier's codec, so phone callers don't need a matching format.

### Data retention and external storage

`data_retention_policy` takes one of two shapes:

| Value | Behavior |
| --- | --- |
| `{"zero_data_retention": True}` | Phonic retains no transcripts or audio for the conversation |
| `{"zero_data_retention": False, "transcripts": {"delete_after_hours": 24}, "audio_recordings": {"delete_after_hours": None}}` | Phonic deletes each after the given number of hours (a positive whole number). `None` keeps it indefinitely |

`external_storage_policy` is the snake_case name of an [external storage policy](https://docs.phonic.ai/api-reference/external-storage-policies/create) in the same project. Phonic delivers the conversation's transcript and audio to that policy's bucket. It requires `{"zero_data_retention": True}`. `None` turns delivery off.

Both default to the Phonic agent's settings (`phonic_agent`), or to no retention limit and no external storage without one. Both are fixed for the conversation, so they can't be changed through `update_options`. Custom and zero data retention require Phonic's Enterprise plan; on other plans only the default never-delete policy is accepted. See [Data Retention](https://docs.phonic.ai/docs/platform/retention).

```python
RealtimeModel(
    data_retention_policy={"zero_data_retention": True},
    external_storage_policy="my_storage_policy",
)
```

### Per-tool configuration

`configs_for_tools` takes one entry per tool you want to customize. Each entry is keyed by the tool `name`; every other field is optional and falls back to the plugin default when omitted. Tools with no entry keep the defaults.

```python
RealtimeModel(
    configs_for_tools=[
        {"name": "transfer_call", "forbid_speech_after_tool_call": True},
        {"name": "submit_form", "forbid_tool_call_after_speech": True},
    ],
)
```

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | `str` | — | Tool this config applies to (required) |
| `require_speech_before_tool_call` | `bool` | `False` | Require the agent to speak before the tool can be called |
| `forbid_speech_after_tool_call` | `bool` | `False` | Suppress the auto-generated spoken reply after the tool. Use for tools that always hand off to another agent (a non-handoff tool set here would leave the agent silent). An async tool with `wait_for_response` still speaks its result. |
| `forbid_tool_call_after_speech` | `bool` | `False` | Drop the tool call if the agent already spoke this turn |
| `allow_tool_chaining` | `bool` | `False` | Allow another tool call immediately after this tool's output |
| `execution_mode` | `str` | `"sync"` | `"sync"` or `"async"`. The agent waits for a sync tool's output before it continues, and a caller interruption marks the call interrupted. With an async tool it keeps talking while the tool runs and replies when the output arrives. |
| `wait_for_response` | `bool` | `False` | **Async tools only.** Keep the caller engaged and make no other tool calls until this tool's output arrives. Can't be combined with `allow_tool_chaining`. |
| `uninterruptible` | `bool` | `False` | **Sync tools only.** Caller speech can't interrupt the agent while this tool call is running. |
| `can_run_during_user_speech` | `bool` | `False` | Let the agent call this tool while the caller is still speaking. |
| `tool_call_output_timeout_ms` | `int` | `60000` | How long Phonic waits for this tool's output. |
| `respond_after_sec` | `float` | — | **`choose_not_to_respond` only.** Seconds to wait after the tool fires; if the user stays silent, the agent speaks a follow-up. Omit to keep the default (stay silent). |
| `speech_before_tool_call` | `str` | — | **`keypad_input` / `natural_conversation_ending` only.** `required` \| `optional` \| `suppressed`. |

The plugin always sends tool calls with `wait_for_speech_before_tool_call` on; this is not configurable per tool.

Combinations Phonic rejects (`wait_for_response` on a sync tool or with `allow_tool_chaining`, `uninterruptible` on an async tool) raise a `ValueError` when the model is created or updated, rather than ending the session.

For a slow lookup the agent should wait on, use an async tool with `wait_for_response` and `forbid_speech_after_tool_call`, and leave `allow_tool_chaining` off. The agent acknowledges the request, keeps the caller engaged without calling other tools, and speaks the result when it arrives. Without `forbid_speech_after_tool_call`, the agent may keep talking after the acknowledgement and guess at the result.

```python
RealtimeModel(
    configs_for_tools=[
        {
            "name": "check_order_status",
            "execution_mode": "async",
            "wait_for_response": True,
            "forbid_speech_after_tool_call": True,
        },
    ],
)
```

> **Deprecated:** the top-level `forbid_speech_after_tool_call: list[str]` option still works but is deprecated — it now folds each listed tool into `configs_for_tools` as `forbid_speech_after_tool_call=True` (an explicit `configs_for_tools` entry wins) and logs a warning. Prefer `configs_for_tools`.

### Built-in tools

Phonic's built-in tools — `choose_not_to_respond`, `keypad_input`, `natural_conversation_ending` — are enabled by listing their names in `phonic_tools`, alongside any Webhook tools. To configure one, add a `configs_for_tools` entry keyed by the same name (`respond_after_sec` for `choose_not_to_respond`; `speech_before_tool_call` for the other two). A built-in listed without a config uses its Phonic-side defaults.

```python
RealtimeModel(
    phonic_tools=["choose_not_to_respond", "keypad_input"],
    configs_for_tools=[
        {"name": "choose_not_to_respond", "respond_after_sec": 5},
    ],
)
```

If you already have an agent set up on the Phonic platform, you can use the `phonic_agent` option to specify the agent name. As a note, configuration options you set in the LiveKit Agents SDK will override the agent settings set on the Phonic platform. This means the system prompt you have set on the Phonic platform will be ignored in favor of the `instructions` field set on the LiveKit `Agent`. Likewise, options explicitly set in the `RealtimeModel` constructor will override the Phonic agent's settings.

If you have Webhook tools set up on the Phonic platform, you can use `phonic_tools` to make them available to your agent, together with Phonic's [built-in tools](#built-in-tools). Custom function tools you define on the LiveKit `Agent` are also supported and run over the websocket.
