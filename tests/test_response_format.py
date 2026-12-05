from __future__ import annotations

from typing import Literal

import pytest
from jsonschema import Draft202012Validator, ValidationError
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    ValidationError as PydanticValidationError,
)
from typing_extensions import TypeAliasType

from livekit.agents.llm.utils import (
    _json_schema_allows_null,  # null-acceptance checker; asserts the wire schema
    to_openai_response_format,
)

pytestmark = pytest.mark.unit


def _wire_property(response_format: type, field: str) -> tuple[dict, dict]:
    schema = to_openai_response_format(response_format)["json_schema"]["schema"]
    return schema["properties"][field], schema


class _ResponseFormat(BaseModel):
    label: str = "default"
    description: str | None = None


def test_response_format_drops_defaults_and_keeps_fields_required() -> None:
    response_format = to_openai_response_format(_ResponseFormat)
    schema = response_format["json_schema"]["schema"]

    assert schema["required"] == ["label", "description"]
    # a defaulted non-nullable field stays non-nullable: the model must produce
    # a value, and plain pydantic validation accepts whatever it returns
    assert schema["properties"]["label"]["type"] == "string"
    assert "default" not in schema["properties"]["label"]
    # a genuinely nullable field keeps accepting null
    assert _json_schema_allows_null(schema["properties"]["description"], root=schema)


def test_response_format_literal_default_not_nullable() -> None:
    class Response(BaseModel):
        label: Literal["a", "b"] = "a"

    prop, root = _wire_property(Response, "label")
    assert not _json_schema_allows_null(prop, root=root)
    assert "default" not in prop


def test_response_format_union_default_not_nullable() -> None:
    class Response(BaseModel):
        value: int | str = 5

    prop, root = _wire_property(Response, "value")
    assert not _json_schema_allows_null(prop, root=root)


def test_response_format_nested_model_default_not_nullable() -> None:
    class Child(BaseModel):
        x: int = 1

    class Response(BaseModel):
        child: Child = Child()

    prop, root = _wire_property(Response, "child")
    assert not _json_schema_allows_null(prop, root=root)


def test_response_format_genuine_null_via_enum_preserved() -> None:
    # nullability expressed through enum membership is real nullability, not a default
    class Response(BaseModel):
        value: Literal["x", None] = "x"

    prop, root = _wire_property(Response, "value")
    assert _json_schema_allows_null(prop, root=root)


def test_response_format_payload_validates_with_plain_model_validate() -> None:
    # the decode contract: a schema-conforming payload passes direct validation,
    # with no sentinel resolution step
    class Child(BaseModel):
        x: int = 1

    class Response(BaseModel):
        child: Child = Child()
        label: str = "a"

    payload = {"child": {"x": 2}, "label": "b"}
    assert Response.model_validate(payload) == Response(child=Child(x=2), label="b")


class _StringResponse(BaseModel):
    value: Literal["known"] | None


class _IntegerResponse(BaseModel):
    value: Literal[1] | None


class _BooleanResponse(BaseModel):
    value: Literal[True] | None


class _EnumResponse(BaseModel):
    value: Literal["first", "second"] | None


@pytest.mark.parametrize(
    ("response_type", "values"),
    [
        (_StringResponse, ["known"]),
        (_IntegerResponse, [1]),
        (_BooleanResponse, [True]),
        (_EnumResponse, ["first", "second"]),
    ],
)
def test_nullable_literal_response_schema_accepts_null_and_the_literals(
    response_type: type[BaseModel], values: list[object]
) -> None:
    wire_schema = to_openai_response_format(response_type)["json_schema"]["schema"]
    validator = Draft202012Validator(wire_schema)
    for payload in ({"value": v} for v in [None, *values]):
        response_type.model_validate(payload)
        validator.validate(payload)
    with pytest.raises(ValidationError):
        validator.validate({"value": "invalid"})


def test_nullable_type_alias_response_schema() -> None:
    choice_alias = TypeAliasType("_ChoiceAlias", Literal["accept", "reject"] | None)

    class _AliasResponse(BaseModel):
        verdict: choice_alias
        described_verdict: choice_alias = Field(description="Explained verdict")

    wire_schema = to_openai_response_format(_AliasResponse)["json_schema"]["schema"]
    assert wire_schema["$defs"]["_ChoiceAlias"] == {
        "type": ["string", "null"],
        "enum": ["accept", "reject", None],
    }
    assert wire_schema["properties"]["described_verdict"] == {
        "description": "Explained verdict",
        "type": ["string", "null"],
        "enum": ["accept", "reject", None],
    }

    validator = Draft202012Validator(wire_schema)
    for valid_payload in (
        {"verdict": None, "described_verdict": None},
        {"verdict": "accept", "described_verdict": "reject"},
        {"verdict": None, "described_verdict": "accept"},
    ):
        _AliasResponse.model_validate(valid_payload)
        validator.validate(valid_payload)

    for invalid_payload in (
        {"verdict": "invalid", "described_verdict": "accept"},
        {"verdict": None, "described_verdict": "invalid"},
    ):
        with pytest.raises(PydanticValidationError):
            _AliasResponse.model_validate(invalid_payload)
        with pytest.raises(ValidationError):
            validator.validate(invalid_payload)


def test_nullable_definition_outer_enum_restriction_preserved() -> None:
    class _RestrictedChoice(RootModel[Literal["yes", "no"] | None]):
        model_config = ConfigDict(json_schema_extra={"enum": ["yes", None]})

    class _RestrictedResponse(BaseModel):
        choice: _RestrictedChoice
        described_choice: _RestrictedChoice = Field(description="Restricted choice")

    wire_schema = to_openai_response_format(_RestrictedResponse)["json_schema"]["schema"]
    assert wire_schema["$defs"]["_RestrictedChoice"] == {
        "type": ["string", "null"],
        "enum": ["yes", None],
    }
    assert wire_schema["properties"]["described_choice"] == {
        "description": "Restricted choice",
        "type": ["string", "null"],
        "enum": ["yes", None],
    }

    validator = Draft202012Validator(wire_schema)
    for valid_payload in (
        {"choice": "yes", "described_choice": None},
        {"choice": None, "described_choice": "yes"},
    ):
        _RestrictedResponse.model_validate(valid_payload)
        validator.validate(valid_payload)

    for invalid_payload in (
        {"choice": "no", "described_choice": "yes"},
        {"choice": "yes", "described_choice": "no"},
    ):
        with pytest.raises(ValidationError):
            validator.validate(invalid_payload)


def test_referencing_field_enum_intersects_nullable_definition_enum() -> None:
    _NarrowedChoiceAlias = TypeAliasType("_NarrowedChoiceAlias", Literal["yes", "no"] | None)

    class _FieldEnumResponse(BaseModel):
        narrowed: _NarrowedChoiceAlias = Field(json_schema_extra={"enum": ["yes", "maybe", None]})
        required_only: _NarrowedChoiceAlias = Field(json_schema_extra={"enum": ["yes"]})

    wire_schema = to_openai_response_format(_FieldEnumResponse)["json_schema"]["schema"]
    assert wire_schema["$defs"]["_NarrowedChoiceAlias"] == {
        "type": ["string", "null"],
        "enum": ["yes", "no", None],
    }
    assert wire_schema["properties"]["narrowed"] == {
        "type": ["string", "null"],
        "enum": ["yes", None],
    }
    assert wire_schema["properties"]["required_only"] == {
        "type": ["string", "null"],
        "enum": ["yes"],
    }

    validator = Draft202012Validator(wire_schema)
    for valid_payload in (
        {"narrowed": "yes", "required_only": "yes"},
        {"narrowed": None, "required_only": "yes"},
    ):
        _FieldEnumResponse.model_validate(valid_payload)
        validator.validate(valid_payload)

    for invalid_payload in (
        {"narrowed": "maybe", "required_only": "yes"},
        {"narrowed": "no", "required_only": "yes"},
        {"narrowed": "yes", "required_only": None},
        {"narrowed": "yes", "required_only": "no"},
    ):
        with pytest.raises(ValidationError):
            validator.validate(invalid_payload)

    with pytest.raises(PydanticValidationError):
        _FieldEnumResponse.model_validate({"narrowed": "maybe", "required_only": "yes"})
