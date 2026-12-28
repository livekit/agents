# Krisp VIVA Plugin for LiveKit Agents

Real-time noise reduction for LiveKit voice agents using [Krisp's VIVA SDK](https://krisp.ai).

## Features

- **`voice_isolation()`**: Real-time voice isolation and noise reduction `FrameProcessor`
- **`voice_isolation_telephony()`**: Voice isolation tuned for telephony audio (for example, SIP participants)
- **`TurnDetector`**: End-of-turn detection with Krisp VIVA Turn Taking *(Krisp license only)*
- **`InterruptionDetector`**: Tells genuine interruptions from backchannels with Krisp VIVA
  Interruption Prediction *(Krisp license only)*
- **`AICallerDetector`**: Detects whether a caller's voice is synthetic, using the Krisp AI Caller Detection API. See [AI Caller Detection](#ai-caller-detection)

## Installation

```bash
pip install livekit-plugins-krisp
```

That's it. The default backend is bundled with the plugin and authenticates through
LiveKit Cloud using the room's credentials — no separate SDK download, license key,
or model file is required.

> Using your own [Krisp license](#alternative-krisp-license-auth) instead?
> That path has additional prerequisites — see below.

## Quick Start

By default, `krisp.voice_isolation()` uses **LiveKit Cloud** authentication: the
bundled backend ships the voice isolation model and authenticates against LiveKit Cloud
using the room JWT the agent framework hands to the `FrameProcessor` automatically.

```python
from livekit.agents import AgentSession, Agent, JobContext, inference, room_io
from livekit.plugins import krisp, openai

@server.rtc_session()
async def entrypoint(ctx: JobContext):
    # Default: LiveKit Cloud auth + bundled model. No keys or model files.
    noise_cancellation = krisp.voice_isolation(
        noise_suppression_level=100.0,  # 0.0-100.0
    )

    session = AgentSession(
        vad=inference.VAD(),
        stt=openai.STT(),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=openai.TTS(),
    )

    # Start session with RoomIO and pass the FrameProcessor directly
    await session.start(
        agent=MyAgent(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=noise_cancellation,  # Pass the FrameProcessor directly
            ),
        ),
    )
```

For telephony audio, use `krisp.voice_isolation_telephony()` instead — it takes the
same options and behaves identically, but selects a voice isolation model tuned for
telephony.

**Audio Pipeline:** `Room → RoomIO (with voice_isolation) → VAD → STT → LLM`

## Configuration

### `voice_isolation()` / `voice_isolation_telephony()` options

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `auth_provider` | `LiveKitCloudAuthProvider \| KrispLicenseAuthProvider` | `LiveKitCloudAuthProvider` | Authentication backend. Defaults to LiveKit Cloud. See [the alternative](#alternative-krisp-license-auth). |
| `noise_suppression_level` | float | 100.0 | Noise reduction intensity, from 0.0 to 100.0. Ints are converted to float. |

> **Note:** a `noise_suppression_level` below `100.0` lets background voices leak through, and
> they may interrupt the agent.

Input frames of any size and sample rate are buffered and adapted automatically.

### Runtime control

Both factory functions return a `KrispVivaFilterFrameProcessor`. Adjust it while the
session is running:

```python
noise_cancellation.enabled = False                 # pass audio through unmodified
noise_cancellation.noise_suppression_level = 50.0  # adjust 0.0-100.0 on the fly
noise_cancellation.close()                         # free resources when done
```


## Alternative: Krisp License Auth

> **Most users should use the default LiveKit Cloud path above.** This alternative is for
> running the public Krisp SDK directly with your own Krisp license — for example, when
> using Livekit OSS server.

This path uses the public `krisp_audio` wheel together with a `.kef` model file that you
obtain from Krisp, plus a license key if you use Krisp's UAR build.

### Prerequisites

1. **Krisp Audio SDK** — proprietary, not on public PyPI. Obtain and install it
   separately from [Krisp](https://krisp.ai/developers/):
   ```bash
   pip install krisp-audio
   ```
2. **License key** — only for Krisp's UAR (Usage Auto Reporting) builds, which report
   usage over the network; Krisp's regular builds take none:
   ```bash
   export KRISP_VIVA_SDK_LICENSE_KEY=your-license-key-here
   ```
3. **Noise-reduction model** — a `.kef` model file from Krisp:
   ```bash
   export KRISP_VIVA_FILTER_MODEL_PATH=/path/to/noise_model.kef
   ```

### Usage

Select the license backend by passing `auth_provider`:

```python
from livekit.plugins import krisp

noise_cancellation = krisp.voice_isolation(
    auth_provider=krisp.auth.krisp_license(
        license_key="...",                    # or KRISP_VIVA_SDK_LICENSE_KEY
        model_path="/path/to/noise_model.kef",  # or KRISP_VIVA_FILTER_MODEL_PATH
    ),
    noise_suppression_level=100.0,
)
```

`license_key` and `model_path` fall back to the environment variables above when omitted.
Without an `auth_provider`, setting `KRISP_VIVA_FILTER_MODEL_PATH` selects this backend too.
`KRISP_VIVA_SDK_LICENSE_KEY` alone doesn't, because `TurnDetector` and `InterruptionDetector`
read it as well.

## Turn Taking and Interruption Prediction

`krisp.TurnDetector` and `krisp.InterruptionDetector` run in-process on the public
`krisp_audio` wheel, so they need the same [Krisp license prerequisites](#prerequisites),
plus Krisp `.kef` models: a TT model, an IP model, and a Krisp VAD model that supplies
both with per-frame voice activity.

`InterruptionDetector` needs `krisp-audio` 1.14.0 or later. Both need a build that
includes turn taking and interruption prediction; Krisp's accent-reduction (AR) builds
don't.

```bash
export KRISP_VIVA_SDK_LICENSE_KEY=your-license-key-here  # UAR builds only
export KRISP_VIVA_TT_MODEL_PATH=/path/to/tt.kef
export KRISP_VIVA_IP_MODEL_PATH=/path/to/ip.kef
export KRISP_VIVA_VAD_MODEL_PATH=/path/to/vad.kef
```

```python
from livekit.agents import AgentSession, inference
from livekit.plugins import krisp

session = AgentSession(
    vad=inference.VAD(),
    stt=...,
    llm=...,
    tts=...,
    turn_handling={
        "turn_detection": krisp.TurnDetector(),
        "interruption": {"mode": krisp.InterruptionDetector()},
    },
)
```

- **`TurnDetector`** is a streaming turn detector. Krisp's turn-shift probability rises while
  the user stays silent, so when the user pauses it answers as soon as the probability reaches
  `unlikely_threshold` (default 0.5), or with its latest value after `max_prediction_delay`
  (default 0.8 s). Below the threshold, the session waits the maximum endpointing delay
  before replying.
- **`InterruptionDetector`** scores user speech that overlaps the agent's speech. Speech at
  or above `threshold` (default 0.5) interrupts the agent. Below that, the overlap is
  treated as a backchannel ("uh-huh", "yeah") and the agent keeps talking.

Both accept `model_path`, `vad_model_path`, `license_key`, `vad_threshold` and
`frame_duration_ms` arguments in place of the environment variables.

On Krisp's UAR builds, a process can use only one license key at a time. `TurnDetector`,
`InterruptionDetector` and a `voice_isolation()` on the
[Krisp license auth](#alternative-krisp-license-auth) path must all get the same key: a
component given a different one doesn't start.

## Troubleshooting

### `RuntimeError`: bundled backend missing
If the default (LiveKit Cloud) backend reports a missing wheel, the install is likely
broken. Reinstall the plugin:
```bash
pip install --force-reinstall livekit-plugins-krisp
```
Alternatively, fall back to the [Krisp license auth](#alternative-krisp-license-auth) path.

### "Krisp license key is required by this krisp-audio build" or licensing errors *(license auth only)*
Krisp's UAR builds need a license key. Pass `license_key=...` or set:
```bash
export KRISP_VIVA_SDK_LICENSE_KEY=your-license-key-here
```

### "Krisp is already running with a different license key" *(license auth only)*
On Krisp's UAR builds, a process can use only one license key at a time. Pass every Krisp
component the same `license_key=...`, or omit it and set `KRISP_VIVA_SDK_LICENSE_KEY`.

### "Krisp model path is required" *(license auth only)*
Pass `model_path=...` or set:
```bash
export KRISP_VIVA_FILTER_MODEL_PATH=/path/to/model.kef
```
`TurnDetector` and `InterruptionDetector` report a missing TT, IP or VAD model the same way;
set the variable the error names.

### "Unsupported sample rate"
Supported: 8000, 16000, 24000, 32000, 44100, 48000 Hz

### Silent output
- Verify the model file is valid *(license auth only)*
- Test with known noisy audio

## License

The source code in this package (`livekit-plugins-krisp`) is licensed under the
**Apache-2.0** license.

The **default backend** is a separate, closed-source wheel (`livekit-plugins-krisp-internal`)
that is installed automatically as a dependency. It is **proprietary** and distributed under
the [LiveKit Terms of Service](https://livekit.io/legal/terms-of-service). That wheel bundles
the Krisp VIVA SDK along with its third-party open-source components, whose attribution
notices are shipped inside the wheel.

The **Krisp license alternative** (`KrispLicenseAuthProvider`) instead needs a manual install of the proprietary Krisp
Audio SDK together with your own Krisp license key and model file, governed by your agreement
with [Krisp](https://krisp.ai).

## AI Caller Detection

`AICallerDetector` streams one participant's audio to the Krisp AI Caller Detection API and
returns one result: a verdict and a score for how likely the voice is synthetic. It is separate
from noise reduction and authenticates with a Krisp API key (`KRISP_API_KEY`).

```python
from livekit.plugins import krisp

detector = krisp.AICallerDetector()  # reads KRISP_API_KEY
async with detector.stream(metadata={"call_id": room_name}) as stream:
    async for event in audio_stream:      # rtc.AudioStream of the caller's track
        stream.push_frame(event.frame)
    ...
    result = await stream.result()
    # result.verdict: human | uncertain | suspicious | synthetic | unknown
    # result.synthetic_score: 0 to 1, or None when the verdict is unknown
```

The stream sends audio in real time and fills gaps with silence, retries a failed session once,
and always resolves to a result: an API or network failure gives `verdict="unknown"` with a
`reason` instead of raising.

[`examples/caller_detection`](examples/caller_detection) is a ready-to-run connector built on it:
a hidden agent that screens the caller on a SIP call and publishes the result as a room data
message and an OpenTelemetry event.
