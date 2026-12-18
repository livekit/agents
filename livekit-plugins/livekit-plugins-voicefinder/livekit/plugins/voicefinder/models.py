from typing import Literal

# "voyager-1": HTTP, one request per sentence (default).
# "pulsar-1": low-latency streaming over a WebSocket. Preview (early access).
TTSModels = Literal["voyager-1", "pulsar-1"]

# WAV rates the API delivers natively; 8 and 16 kHz are downsampled server-side for telephony.
TTSSampleRates = Literal[8000, 16000, 24000, 44100, 48000]
