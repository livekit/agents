<!-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. -->
<!-- SPDX-FileCopyrightText: Copyright 2025 LiveKit, Inc. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# NVIDIA plugin for LiveKit Agents

Support for NVIDIA Speech AI services in LiveKit Agents.

## Installation

```bash
pip install livekit-plugins-nvidia
```

## Pre-requisites

You can either:

1. Use an API key from NVIDIA. It can be set as an environment variable: `NVIDIA_API_KEY`
2. Use your self-hosted [NIM](https://developer.nvidia.com/nim) server.

## Usage

```python
from livekit.plugins import nvidia

stt = nvidia.STT(
    model="parakeet-1.1b-en-US-asr-streaming-silero-vad-sortformer",
    inference_mode="streaming",
    server="grpc.nvcf.nvidia.com:443",
    use_ssl=True,
    endpointing=nvidia.EndpointingConfig(mode="low_latency"),
)

tts = nvidia.TTS(
    voice="Magpie-Multilingual.EN-US.Leo",
    sample_rate=16000,
    inference_mode="online",
)
```

STT defaults to `inference_mode="auto"`; use `"streaming"` or `"offline"` to
match the deployed model. TTS defaults to `"online"`; use `"offline"` for batch
models.

For local NVIDIA Speech deployments, pass the local `server` and set
`use_ssl=False` when TLS is not enabled.

## Nemotron Transcribe

[Nemotron Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B)
is served over HTTP and transcribes one finished segment per request. It does not
stream, so use `TranscribeSTT` with a VAD. The example uses the Silero VAD, which
is a separate install:

```bash
pip install "livekit-agents[silero]"
```

```python
from livekit.agents import AgentSession
from livekit.plugins import nvidia, silero

session = AgentSession(
    vad=silero.VAD.load(),
    stt=nvidia.TranscribeSTT(
        base_url="http://localhost:9000/v1",
        language="en",
        prompt=nvidia.TranscribeSTT.contextual_prompt(["LiveKit", "Nemotron"]),
    ),
    # ...
)
```

`prompt` is optional. Use a prompt template from the NIM documentation. List only terms that are
likely to be spoken, because a listed term that is not in the audio can appear in
the transcript.

A key that you pass to `TranscribeSTT` as `api_key` is always sent. When you pass
none, it reads `NVIDIA_API_KEY`, but only for an `https://` `base_url`. It does not
send that variable over plain `http`, so an `http` server never receives it. An
`https` server does receive it. To send no key to such a server, pass `api_key=""`.
For an `http` server that needs a key, pass `api_key`. The Transcribe NIM itself
needs no key.
