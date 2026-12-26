"""System One wire format shared by decision plugins and LiveKit Inference."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field
from pydantic_core import to_jsonable_python

from .. import _core
from .decisions import Decision, DecisionResponse, DecisionResult

__all__ = ["Response", "encode_question", "decode_answers"]


class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None


class Response(BaseModel):
    answers: dict[str, Any]
    model: str = ""
    usage: Usage = Field(default_factory=Usage)
    id: str = ""

    def decode(
        self,
        *,
        provider: str,
        request_id: str,
        invalid: str = "invalid decision answer",
        fallback_model: str = "",
    ) -> DecisionResponse:
        results, errors = decode_answers(self.answers, invalid=invalid)
        return DecisionResponse(
            results=results,
            errors=errors,
            model=self.model or fallback_model,
            provider=provider,
            request_id=request_id,
            input_tokens=self.usage.input_tokens,
            output_tokens=self.usage.output_tokens,
        )


def encode_question(definition: Decision) -> dict[str, Any]:
    return _core.decision_question(definition)


def decode_answers(
    answers: dict[str, Any], *, invalid: str = "invalid decision answer"
) -> tuple[dict[str, DecisionResult], dict[str, str]]:
    """Decode a response's ``answers`` into results and per-decision errors."""
    # Python SDKs can return integer object keys and non-finite floats.
    response = _core.decision_answers(to_jsonable_python(answers, inf_nan_mode="null"), invalid)
    return response.results, response.errors
