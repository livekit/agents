# Copyright 2023 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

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

from ._http import Configuration, HTTPClient

DecisionModels = Literal["Microsoft-Decision-1"]


class DecisionModel(llm.DecisionModel):
    """Microsoft-Decision-1 through a Microsoft Foundry deployment's System One endpoint.

    Example::

        model = microsoft_ai.DecisionModel()
        response = await model.evaluate(
            input=chat_ctx,
            decisions={"handoff": llm.Probability("The caller requests a human.")},
        )

    Args:
        url: Full POST endpoint, or MICROSOFT_AI_DECISION_URL, e.g.
            ``https://<resource>.services.ai.azure.com/providers/microsoft/v1/systemone``.
        model: Foundry deployment name of Microsoft-Decision-1, or
            MICROSOFT_AI_DECISION_MODEL.
        api_key: Foundry resource key, or MICROSOFT_AI_DECISION_API_KEY, sent using
            auth_header.
        auth_header: api-key (the default) or Authorization (with Bearer prefix, for
            an Entra ID token), or MICROSOFT_AI_DECISION_AUTH_HEADER.
        headers: Explicit authentication headers instead of api_key/auth_header.
        http_session: Optional caller-owned HTTP session. Defaults to the job's HTTP
            session; outside a job, use ``async with http.open()``.
        env_file: Explicit dotenv file, or MICROSOFT_AI_ENV_FILE. Constructor
            arguments override environment variables, which override this file.
    """

    def __init__(
        self,
        *,
        url: str | None = None,
        model: DecisionModels | str | None = None,
        api_key: str | None = None,
        auth_header: Literal["Authorization", "api-key"] | None = None,
        headers: Mapping[str, str] | None = None,
        http_session: http.HttpSession | None = None,
        env_file: str | Path | None = None,
    ) -> None:
        super().__init__(
            capabilities=DecisionCapabilities(decision_kinds=["probability", "choice", "score"])
        )
        config = Configuration(env_file)
        self._model = config.required(model, "MICROSOFT_AI_DECISION_MODEL")
        self._session = http_session
        self._client = HTTPClient(
            config=config,
            service="DECISION",
            url=url,
            api_key=api_key,
            headers=headers,
            http_session=http_session,
            auth_header=auth_header,
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "microsoft_ai"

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
                self._client.url,
                headers={**extra_headers, **self._client.headers},
                json={"model": self._model, "state": input, "questions": questions},
                conn_options=conn_options,
            ) as response:
                request_id = response.headers.get("x-request-id") or response.headers.get(
                    "apim-request-id", ""
                )
                if response.status != 200:
                    raise APIStatusError(
                        "Microsoft AI decision request failed",
                        status_code=response.status,
                        request_id=request_id or None,
                        body=await response.text(),
                    )
                parsed = systemone.Response.model_validate(await response.json())
            return parsed.decode(
                provider=self.provider,
                request_id=parsed.id or request_id,
                invalid="invalid Microsoft AI decision answer",
            )
        except ValueError:
            raise APIError("invalid Microsoft AI decision response", kind="protocol") from None
