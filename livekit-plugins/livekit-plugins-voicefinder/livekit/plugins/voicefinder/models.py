from typing import Literal

TTSModels = Literal["voyager-1"]

# WAV rates the API delivers natively; 8 and 16 kHz are downsampled server-side for telephony.
TTSSampleRates = Literal[8000, 16000, 24000, 44100, 48000]
