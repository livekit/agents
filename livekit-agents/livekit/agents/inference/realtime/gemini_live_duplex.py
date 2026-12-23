from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import urlencode, urlparse, urlunparse

import aiohttp

from livekit.agents import llm
from livekit.agents._exceptions import APIError
from livekit.agents.inference._utils import (
    HEADER_INFERENCE_PROVIDER,
    RegionRestriction,
    _resolve_provider,
    _resolve_region_restrictions,
    create_access_token,
    create_api_error_from_response,
    get_default_inference_url,
    get_inference_headers,
    resolve_credentials,
)
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import images

from ...llm._realtime.gemini_live_duplex import (
    GeminiLiveDuplexModel as _GeminiLiveDuplexModel,
    GeminiLiveDuplexSession as _GeminiLiveDuplexSession,
    ThinkingLevel,
)
from .._realtime_models import GoogleDuplexModels


@dataclass
class _InferenceOptions:
    model: str
    provider: str | None
    api_key: str
    api_secret: str
    region_restriction: RegionRestriction | None = None


class GeminiLiveDuplexModel(_GeminiLiveDuplexModel):
    """Gemini Live Duplex full-duplex voice model, served through LiveKit Inference.

    The gateway relays the Live Interactions API, so this speaks the same protocol as the Google
    plugin's ``GeminiLiveDuplexModel``, authenticated with LiveKit credentials.
    """

    def __init__(
        self,
        model: GoogleDuplexModels | str,
        *,
        provider: NotGivenOr[str | None] = NOT_GIVEN,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        thinking_level: NotGivenOr[ThinkingLevel | str] = NOT_GIVEN,
        image_encode_options: NotGivenOr[images.EncodeOptions] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """
        Instructions and voice are fixed once the session starts; function tools can change. The
        model takes no text mid-session: the conversation so far is seeded when an interaction is
        created, and the model greets the caller only if its instructions say to.

        Args:
            model: Provider-prefixed model, for example ``google/gemini-live-duplex-1``.
            provider: Deprecated. Provider pinning will no longer be supported on
                March 1, 2027. Omit this argument to let LiveKit route requests and
                use fallback providers.
            region_restrictions: Region whose provider endpoints may serve this model, such as
                ``"eu"``. It also covers fallback models. A request that no endpoint there
                can serve fails. See :data:`RegionRestriction`.
            base_url: LiveKit Inference URL; defaults to ``LIVEKIT_INFERENCE_URL`` or the
                LiveKit Cloud gateway.
            api_key: LiveKit API key; defaults to the LiveKit environment.
            api_secret: LiveKit API secret; defaults to the LiveKit environment.
            voice: Prebuilt voice such as ``Kore`` or ``Puck``. The server default is ``Fola``.
            language: Spoken language; only ``en-US`` is supported.
            thinking_level: Depth of the bundled background reasoning model. The server default
                is ``medium``.
            image_encode_options: How video frames are encoded to JPEG before sending.
            http_session: Optional shared HTTP session.
            conn_options: Retry/backoff and connection settings.
        """
        if "/" not in model:
            raise ValueError(
                "model must be provider-prefixed, for example 'google/gemini-live-duplex-1'"
            )
        region_restriction = _resolve_region_restrictions(region_restrictions)
        resolved_api_key, resolved_api_secret = resolve_credentials(api_key, api_secret)
        super().__init__(
            # the gateway pins the model too; interaction.create names it as Google does
            model=model.split("/", 1)[1],
            base_url=_interactions_url(base_url or get_default_inference_url(region_restriction)),
            voice=voice,
            language=language,
            thinking_level=thinking_level,
            image_encode_options=image_encode_options,
            http_session=http_session,
            conn_options=conn_options,
        )
        self._inference_opts = _InferenceOptions(
            model=model,
            provider=_resolve_provider(provider=provider),
            region_restriction=region_restriction,
            api_key=resolved_api_key,
            api_secret=resolved_api_secret,
        )

    @classmethod
    def from_model_string(cls, model: str) -> GeminiLiveDuplexModel:
        """Create a GeminiLiveDuplexModel instance from a model string"""
        return cls(model)

    @property
    def model(self) -> str:
        return self._inference_opts.model

    @property
    def provider(self) -> str:
        return "livekit"

    def session(self) -> GeminiLiveDuplexSession:
        return GeminiLiveDuplexSession(self)


class GeminiLiveDuplexSession(_GeminiLiveDuplexSession):
    def __init__(self, duplex_model: GeminiLiveDuplexModel) -> None:
        self._inference_model = duplex_model
        super().__init__(duplex_model)

    def _create_ws_url_and_headers(self) -> tuple[str, dict[str, str]]:
        opts = self._inference_model._inference_opts
        url = f"{self._opts.base_url}?{urlencode({'model': opts.model})}"
        headers = get_inference_headers(region_restriction=opts.region_restriction)
        # signed per connection, so a reconnect never presents an expired token
        headers["Authorization"] = f"Bearer {create_access_token(opts.api_key, opts.api_secret)}"
        if opts.provider:
            headers[HEADER_INFERENCE_PROVIDER] = opts.provider
        return url, headers

    def _create_ws_handshake_error(self, error: aiohttp.WSServerHandshakeError) -> APIError:
        """Preserve gateway status, quota details, request ID, and retry policy on refusal."""
        return create_api_error_from_response(error)

    async def _update_tools(self, tools: list[llm.Tool]) -> None:
        hosted = sorted(
            tool.id
            for tool in llm.ToolContext(tools).flatten()
            if isinstance(tool, llm.ProviderTool)
        )
        if hosted:
            # hosted tools bill separately from the connected time the gateway meters
            raise llm.RealtimeError(
                f"LiveKit Inference does not run hosted tools on Gemini Live Duplex, so the model "
                f"can never call {hosted}. Use function tools, or the Google plugin's "
                f"GeminiLiveDuplexModel directly."
            )
        await super()._update_tools(tools)


def _interactions_url(base_url: str) -> str:
    """The websocket URL of the Live Interactions endpoint under ``base_url``."""
    parsed = urlparse(base_url)
    scheme = {"http": "ws", "https": "wss"}.get(parsed.scheme, parsed.scheme)
    path = parsed.path.rstrip("/")
    if not path.endswith("/interactions/live"):
        path = f"{path}/interactions/live"
    return urlunparse((scheme, parsed.netloc, path, "", "", ""))
