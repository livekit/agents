"""Rabel Bell wraps another streaming STT; the wire belongs to the wrapped provider.

livekit-plugins/livekit-plugins-rabel/README.md (Usage, Limits)
The wrapper adds no wire protocol of its own: it forwards audio, flushes and end of input to the
wrapped stream and passes its events on. This entry runs the shared scenarios through
`rabel.STT` around Deepgram's real client and Deepgram's contract, so the wrapper must keep the
provider's drain, flush, cancellation, close, retry and fallback behavior intact. Bell's own
connection is pointed at a closed local port: it fails open, and the wrapped stream is unchanged.
"""

import importlib.util
import socket
from pathlib import Path

from tests.stt_harness.protocol import Provider, RequestError

_DEEPGRAM = Path(__file__).resolve().parents[2] / "livekit-plugins-deepgram/tests/stt_protocol.py"


def _deepgram_contract():
    spec = importlib.util.spec_from_file_location("rabel_wrapped_deepgram_protocol", _DEEPGRAM)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _closed_local_url() -> str:
    # a port that was free a moment ago: Bell's connection is refused there, as by an API that is
    # down, and the wrapper must pass the speech-to-text through unchanged
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


def create_stt(server, monkeypatch):
    from livekit.plugins import rabel
    from livekit.plugins.deepgram import STT

    inner = STT(api_key="test-key", base_url=server.ws_url, sample_rate=16000)
    return rabel.STT(inner, api_key="test-key", base_url=_closed_local_url())


PROVIDERS = (
    Provider(
        "rabel_deepgram",
        _deepgram_contract().Listen,
        create_stt,
        (__doc__.splitlines()[2],),
        # the wrapped provider's documented rejections reach the wrapper's caller as they are
        request_errors=(
            RequestError("auth", http_status=401),
            RequestError(
                "invalid_audio", close_code=1008, close_reason="DATA-0000", after_audio=True
            ),
        ),
    ),
)
