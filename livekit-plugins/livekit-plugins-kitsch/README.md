# Kitsch Labs plugin for LiveKit Agents

[Kitsch Labs](https://kitschlabs.com/en) provides Korean and Japanese speech services
for anime characters and other subculture content.

Use the plugin for HTTP or streaming text-to-speech, file transcription, and
realtime speech-to-text with interim and final transcripts.

## Installation

```bash
pip install livekit-plugins-kitsch
```

Set KITSCH_API_KEY to your workspace API key, or pass api_key to TTS and STT.
Choose a voice accessible to your workspace.

## Documentation

- Text-to-speech: https://docs.livekit.io/agents/models/tts/kitsch/
- Speech-to-text: https://docs.livekit.io/agents/models/stt/kitsch/

These documentation pages are pending the plugin release.

## Usage notes

Each TTS stream represents one utterance. Text beyond 5,000 characters is truncated
with a warning. Complete an utterance with flush() or end_input() and create a
new stream for the next utterance.

STT keeps accepting audio while a final transcript is pending. end_input() drains
outstanding finals, while aclose() cancels immediately. Interim transcripts replace
the previous hypothesis. Server VAD commits speech automatically; flush() also
allows manual commits. Streaming requires a server that acknowledges
include_commit_ack in session.updated. Manual requests are matched by
client_event_id, and end_input() waits for both their ACKs and outstanding finals.

HTTP TTS respects the caller's retry options. Streaming TTS cannot replay
incremental input, so it disables retries and logs a warning when overriding
max_retry.

STT respects APIConnectOptions, including retries. After a connection failure,
recovery opens a fresh session for subsequent audio. Use max_retry=0 to disable
recovery. File requests may be repeated when retrying, so account for
provider usage when choosing retry settings.

The plugin uses the LiveKit job HTTP session. Outside a worker, pass an
aiohttp.ClientSession using http_session and manage that session lifetime.

API keys, customer text, audio, and provider error bodies are excluded from plugin
logs. Recording and telemetry settings are controlled by the application.

## Streaming STT protocol

Connect to /v1/speech-to-text/stream with a Bearer API key. Configure mono PCM16
at 24 kHz with server_vad, include_partial, and include_commit_ack before sending
base64 audio in input_audio_buffer.append events. Verify the settings in
session.updated. A manual input_audio_buffer.commit carries a unique event_id.

input_audio_buffer.committed identifies a committed item, including automatic
commits. A separate input_audio_buffer.commit_ack matches client_event_id to the
manual request: committed and already_committed identify an item_id, while empty
has a null item_id. ACKs do not complete transcription. Partial events carry
stable_text and provisional_text; completed events carry the final transcript.
Both use conversation.item.input_audio_transcription and an item_id. Item finals
can precede their manual ACKs. Wait for all requested ACKs and item finals before
closing the connection; there is no separate end-of-input event.
