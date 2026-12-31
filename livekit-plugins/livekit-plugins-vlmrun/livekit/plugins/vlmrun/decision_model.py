# Copyright 2026 LiveKit, Inc.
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

import asyncio
from collections.abc import Mapping, Sequence
from urllib.parse import urlsplit

import aiohttp

from livekit import rtc
from livekit.agents import APIConnectionError, APIError, APIStatusError, APITimeoutError, llm, utils
from livekit.agents.llm import _systemone as systemone
from livekit.agents.llm.decisions import Decision, DecisionCapabilities, DecisionResponse
from livekit.agents.types import NOT_GIVEN, APIConnectOptions, NotGivenOr

from ._common import (
    DEFAULT_CONN_OPTIONS,
    client_headers,
    conn_options_or_default,
    gateway_url,
    resolve_api_key,
)
from .models import DecisionModels


class DecisionModel(llm.DecisionModel):
    """Typed decisions from the VLM Run gateway's System One API.

    Example::

        model = vlmrun.DecisionModel()
        response = await model.evaluate(
            input=chat_ctx,
            decisions={"handoff": llm.Probability("The caller requests a human.")},
        )

    Args:
        model: Gateway model id. Defaults to ``qwen/qwen3.8-27b``.
        api_key: VLM Run API key. Defaults to ``VLMRUN_API_KEY``.
        base_url: Gateway root URL. Defaults to ``VLMRUN_GATEWAY_BASE_URL``, then
            ``VLMRUN_GATEWAY_URL``, then ``https://gateway.vlm.run``.
        http_session: Optional caller-owned aiohttp session. Defaults to the job's HTTP
            session; outside a job, use ``async with utils.http_context.open()``.

    Each attempt times out after 70 s by default, above the gateway's own deadline. Pass
    ``conn_options`` to ``evaluate()`` to change it.
    """

    def __init__(
        self,
        *,
        model: DecisionModels | str = "qwen/qwen3.8-27b",
        api_key: str | None = None,
        base_url: str | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__(
            capabilities=DecisionCapabilities(decision_kinds=["probability", "choice", "score"])
        )
        key = resolve_api_key(api_key)
        if not key:
            raise ValueError(
                "VLMRUN_API_KEY is required, either as argument or set VLMRUN_API_KEY environment variable"  # noqa: E501
            )
        self._model = model
        root = gateway_url(base_url)
        self._url = f"{root}/typesafe/v1/systemone"
        # Host and port only: netloc would carry user:password@ into telemetry.
        parts = urlsplit(root)
        host = parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        self._provider = f"{host}:{parts.port}" if parts.port else host
        self._headers = client_headers(key)
        self._session = http_session

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return self._provider

    async def evaluate(
        self,
        *,
        input: NotGivenOr[str | llm.ChatContext] = NOT_GIVEN,
        decisions: Mapping[str, Decision],
        audio: rtc.AudioFrame | Sequence[rtc.AudioFrame] | None = None,
        conn_options: APIConnectOptions = DEFAULT_CONN_OPTIONS,
        extra_headers: NotGivenOr[Mapping[str, str]] = NOT_GIVEN,
    ) -> DecisionResponse:
        """Evaluate a batch of decisions.

        Args:
            input: Text to evaluate, sent as-is, or a conversation converted to a
                transcript of user and assistant text.
            decisions: Decisions keyed by name.
            audio: Not supported; VLM Run decisions take text input only.
            conn_options: Retry and per-attempt timeout settings. The timeout defaults to
                70 s, above the gateway's own deadline.
            extra_headers: Headers sent with every attempt.

        Each requested name appears in either ``results`` or ``errors``. Request failures
        and malformed responses raise.
        """
        return await super().evaluate(
            input=input,
            decisions=decisions,
            audio=audio,
            conn_options=conn_options_or_default(conn_options),
            extra_headers=extra_headers,
        )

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
        session = self._session or utils.http_context.http_session()
        try:
            async with session.post(
                self._url,
                headers={**extra_headers, **self._headers},
                json={"model": self._model, "state": input, "questions": questions},
                timeout=aiohttp.ClientTimeout(total=conn_options.timeout),
                allow_redirects=False,
            ) as response:
                request_id = response.headers.get("x-request-id", "")
                if response.status != 200:
                    raise APIStatusError(
                        "VLM Run decision request failed",
                        status_code=response.status,
                        request_id=request_id or None,
                        body=await response.text(),
                        retryable=response.status in (408, 429) or 500 <= response.status < 600,
                    )
                parsed = systemone.Response.model_validate(await response.json())
                request_id = parsed.id or request_id
            results, errors = systemone.decode_answers(
                parsed.answers, invalid="invalid VLM Run decision answer"
            )
            return DecisionResponse(
                results=results,
                errors=errors,
                model=parsed.model,
                provider=self.provider,
                request_id=request_id,
                input_tokens=parsed.usage.input_tokens,
                output_tokens=parsed.usage.output_tokens,
            )
        except asyncio.TimeoutError:
            raise APITimeoutError("VLM Run decision request timed out") from None
        except aiohttp.ContentTypeError:
            raise APIError("invalid VLM Run decision response", retryable=False) from None
        except (aiohttp.ClientError, ConnectionError, OSError):
            raise APIConnectionError("VLM Run decision transport failed") from None
        except ValueError:
            raise APIError("invalid VLM Run decision response", retryable=False) from None
