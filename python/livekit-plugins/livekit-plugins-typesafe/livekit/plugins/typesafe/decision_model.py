from __future__ import annotations

import os
from collections.abc import Mapping

from livekit import rtc
from livekit.agents import (
    APIError,
    APIStatusError,
    http,
    llm,
)
from livekit.agents.llm import systemone
from livekit.agents.llm.decisions import Decision, DecisionCapabilities, DecisionResponse
from livekit.agents.types import APIConnectOptions

from .models import DecisionModels, OpenRouterDecisionModels

TYPESAFE_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"


class DecisionModel(llm.DecisionModel):
    """TypeSafe Jev, via the TypeSafe API or OpenRouter (:meth:`with_openrouter`).

    Args:
        model: TypeSafe model identifier.
        api_key: Defaults to TYPESAFE_API_KEY.
        endpoint: Complete HTTP endpoint for batched decisions.
        http_session: Optional caller-owned session. Otherwise uses the job's HTTP
            session. Outside a job, use ``async with http.open()``.
    """

    def __init__(
        self,
        *,
        model: DecisionModels | str = "jev-1.13.0",
        api_key: str | None = None,
        endpoint: str = TYPESAFE_ENDPOINT,
        http_session: http.HttpSession | None = None,
    ) -> None:
        super().__init__(
            capabilities=DecisionCapabilities(decision_kinds=["probability", "choice", "score"])
        )
        key = api_key or os.environ.get("TYPESAFE_API_KEY")
        if not key:
            raise ValueError("TypeSafe requires api_key or TYPESAFE_API_KEY")
        self._api_key = key
        self._model = model
        self._endpoint = endpoint
        self._session = http_session
        self._provider = "typesafe" if endpoint == TYPESAFE_ENDPOINT else "unknown"

    @classmethod
    def with_openrouter(
        cls,
        *,
        model: OpenRouterDecisionModels | str = "typesafe/jev-1.13",
        api_key: str | None = None,
        http_session: http.HttpSession | None = None,
    ) -> DecisionModel:
        """Use OpenRouter's Decisions API. ``api_key`` defaults to OPENROUTER_API_KEY."""
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("TypeSafe via OpenRouter requires api_key or OPENROUTER_API_KEY")
        instance = cls(
            model=model, api_key=key, endpoint=OPENROUTER_ENDPOINT, http_session=http_session
        )
        instance._provider = "openrouter"
        return instance

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return self._provider

    async def _evaluate_impl(
        self,
        *,
        input: str,
        decisions: Mapping[str, Decision],
        conn_options: APIConnectOptions,
        extra_headers: Mapping[str, str],
        audio: rtc.AudioFrame | None = None,
    ) -> DecisionResponse:
        questions = {name: systemone.encode_question(d) for name, d in decisions.items()}
        session = self._session or http.http_session()
        try:
            async with session.post(
                self._endpoint,
                headers={**extra_headers, "Authorization": f"Bearer {self._api_key}"},
                json={"model": self._model, "state": input, "questions": questions},
                conn_options=conn_options,
            ) as response:
                if response.status >= 400:
                    raise APIStatusError(
                        "TypeSafe decision request failed",
                        status_code=response.status,
                        request_id=response.headers.get("x-request-id"),
                    )
                parsed = systemone.Response.model_validate(await response.json())
                request_id = response.headers.get("x-request-id", "")
            return parsed.decode(
                provider=self.provider,
                request_id=parsed.id or request_id,
                invalid="invalid Jev decision answer",
            )
        except ValueError as exc:
            raise APIError("invalid TypeSafe decision response", kind="protocol") from exc
