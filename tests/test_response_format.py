from __future__ import annotations

from typing import Literal

import pytest
from jsonschema import Draft202012Validator, ValidationError
from pydantic import BaseModel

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


def test_to_openai_response_format_caches_and_isolates_mutations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import copy
    from typing import Any, TypedDict

    import pydantic.dataclasses

    from livekit.agents.llm import utils as llm_utils

    class _CachedModel(BaseModel):
        label: str = "a"
        count: int = 1

    class _CachedTypedDict(TypedDict):
        label: str
        count: int

    @pydantic.dataclasses.dataclass
    class _CachedDataclass:
        label: str = "a"
        count: int = 1

    strict_calls = 0
    orig_to_strict = llm_utils._strict.to_strict_json_schema

    def counting_to_strict(*args: Any, **kwargs: Any) -> Any:
        nonlocal strict_calls
        strict_calls += 1
        return orig_to_strict(*args, **kwargs)

    monkeypatch.setattr(llm_utils._strict, "to_strict_json_schema", counting_to_strict)

    for idx, cls in enumerate((_CachedModel, _CachedTypedDict, _CachedDataclass), start=1):
        first = to_openai_response_format(cls)
        expected = copy.deepcopy(first)
        first["json_schema"]["schema"]["properties"]["label"]["type"] = "mutated"
        first["json_schema"]["schema"]["required"].append("injected")

        second = to_openai_response_format(cls)

        assert second == expected
        assert strict_calls == idx, (
            f"expected to_strict_json_schema once per type ({cls.__name__}), got {strict_calls}"
        )


def test_to_openai_response_format_invalidates_on_rebuild_and_collects_local_types() -> None:
    import gc
    import weakref
    from typing import Any, TypedDict

    import pydantic.dataclasses

    def build_local_refs() -> list[weakref.ReferenceType[Any]]:
        class _LocalModel(BaseModel):
            name: str

        class _LocalTypedDict(TypedDict):
            name: str

        @pydantic.dataclasses.dataclass
        class _LocalDataclass:
            name: str

        refs: list[weakref.ReferenceType[Any]] = []
        for cls in (_LocalModel, _LocalTypedDict, _LocalDataclass):
            to_openai_response_format(cls)
            refs.append(weakref.ref(cls))
        return refs

    refs = build_local_refs()
    gc.collect()
    assert all(ref() is None for ref in refs), "cache must not retain local response_format types"

    class _RebuildableModel(BaseModel):
        value: int = 1

    before = to_openai_response_format(_RebuildableModel)
    assert before["json_schema"]["schema"]["properties"]["value"]["type"] == "integer"

    _RebuildableModel.__annotations__["value"] = str
    _RebuildableModel.model_fields["value"].annotation = str
    _RebuildableModel.model_rebuild(force=True)

    after = to_openai_response_format(_RebuildableModel)
    assert after["json_schema"]["schema"]["properties"]["value"]["type"] == "string"

    _RebuildableModel.__name__ = "_RenamedModel"
    renamed = to_openai_response_format(_RebuildableModel)
    assert renamed["json_schema"]["name"] == "_RenamedModel"

    class _MutableTypedDict(TypedDict):
        value: int

    td_before = to_openai_response_format(_MutableTypedDict)
    assert td_before["json_schema"]["schema"]["properties"]["value"]["type"] == "integer"
    _MutableTypedDict.__annotations__["value"] = str
    td_after = to_openai_response_format(_MutableTypedDict)
    assert td_after["json_schema"]["schema"]["properties"]["value"]["type"] == "string"


def test_to_openai_response_format_collects_self_referential_types() -> None:
    import gc
    import weakref
    from typing import Any, TypedDict

    from livekit.agents.llm import utils as llm_utils

    def build_recursive_refs() -> list[weakref.ReferenceType[Any]]:
        class _TreeNode(TypedDict):
            name: str
            children: list[Any]
            parent: Any

        # Replace with live non-stringified generic / union self-references.
        _TreeNode.__annotations__["children"] = list[_TreeNode]
        _TreeNode.__annotations__["parent"] = _TreeNode | None

        class _MutualA(TypedDict):
            b: Any

        class _MutualB(TypedDict):
            a: Any

        _MutualA.__annotations__["b"] = list[_MutualB]
        _MutualB.__annotations__["a"] = _MutualA | None

        class _RecursiveModel(BaseModel):
            name: str
            children: list[_RecursiveModel] = []

        _RecursiveModel.model_rebuild(_types_namespace={"_RecursiveModel": _RecursiveModel})

        refs: list[weakref.ReferenceType[Any]] = []
        for cls in (_TreeNode, _MutualA, _RecursiveModel):
            schema = to_openai_response_format(cls)
            assert schema["type"] == "json_schema"
            refs.append(weakref.ref(cls))
        assert _TreeNode not in llm_utils._RESPONSE_FORMAT_SCHEMA_CACHE
        assert _MutualA not in llm_utils._RESPONSE_FORMAT_SCHEMA_CACHE
        refs.append(weakref.ref(_MutualB))
        return refs

    refs = build_recursive_refs()
    gc.collect()
    assert all(ref() is None for ref in refs), (
        "response-format cache must not retain self-referential or mutually recursive types"
    )
