from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from livekit.agents.inference._utils import (
    RegionRestriction,
    _resolve_region_restrictions,
    get_default_inference_url,
    resolve_credentials,
)

from ...llm._realtime.meta import (
    _INFERENCE_ACCESS_TOKEN,
    _INFERENCE_MODEL_PREFIX,
    RealtimeModel as _RealtimeModel,
    _inference_url,
    _InferenceOptions,
)
from .._realtime_models import MetaRealtimeModels


class RealtimeModel(_RealtimeModel):
    """Meta Muse Realtime Voice authenticated through LiveKit Inference.

    ``inference.RealtimeModel("meta/...")`` and ``llm="meta/muse-realtime-voice-1.0"``
    resolve to it.
    """

    # Hosted agents get LIVEKIT_INFERENCE_URL as an internal http:// cluster URL, which
    # becomes ws://. Direct Meta connections still require wss, except localhost.
    _allow_insecure_ws_url = True

    def __init__(
        self,
        model: MetaRealtimeModels | str = "meta/muse-realtime-voice-1.0",
        *,
        api_key: str | None = None,
        api_secret: str | None = None,
        base_url: str | None = None,
        provider: str | None = None,
        region_restrictions: RegionRestriction | Sequence[RegionRestriction] | None = None,
        **kwargs: Any,
    ) -> None:
        """Create a Muse Realtime Voice model served through LiveKit Inference.

        Args:
            model: The Muse model, such as ``"meta/muse-realtime-voice-1.0"``.
            api_key: LiveKit API key; ``LIVEKIT_INFERENCE_API_KEY``, then ``LIVEKIT_API_KEY``.
            api_secret: LiveKit API secret; ``LIVEKIT_INFERENCE_API_SECRET``, then
                ``LIVEKIT_API_SECRET``.
            base_url: LiveKit Inference URL; ``LIVEKIT_INFERENCE_URL``, or the default for
                your LiveKit project's environment.
            provider: Host that must serve the model, such as ``"meta"``. The session is
                refused if no host in the region matches.
            region_restrictions: Region whose provider endpoints may serve this model, such as
                ``"eu"``. It also covers fallback models. A request that no endpoint there
                can serve fails. See :data:`RegionRestriction`.
            **kwargs: The Muse options, such as ``voice``, ``turn_detection``,
                ``delegation`` and ``web_search``; LiveKit Inference supplies the Meta
                credential and the URL.
        """
        if not kwargs.keys().isdisjoint({"access_token", "url"}):
            raise ValueError("LiveKit Inference supplies the Meta credential and the URL")
        region_restriction = _resolve_region_restrictions(region_restrictions)
        resolved_key, resolved_secret = resolve_credentials(api_key, api_secret)
        super().__init__(
            model=model.removeprefix(_INFERENCE_MODEL_PREFIX),
            access_token=_INFERENCE_ACCESS_TOKEN,
            url=_inference_url(base_url or get_default_inference_url(region_restriction)),
            **kwargs,
        )
        self._opts.inference = _InferenceOptions(
            api_key=resolved_key,
            api_secret=resolved_secret,
            provider=provider,
            region_restriction=region_restriction,
        )

    @classmethod
    def from_model_string(cls, model: str) -> RealtimeModel:
        """Create a RealtimeModel instance from a model string"""
        return cls(model)
