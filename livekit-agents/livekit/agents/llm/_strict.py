from __future__ import annotations

from typing import Any, TypeGuard, TypeVar

from pydantic import BaseModel, TypeAdapter

_T = TypeVar("_T")


def to_strict_json_schema(
    model: type[BaseModel] | TypeAdapter[Any],
    *,
    null_sentinel_for_defaults: bool = False,
) -> dict[str, Any]:
    """Convert a model's JSON schema to the strict dialect the OpenAI API expects.

    Strict mode doesn't support the ``default`` keyword, so defaults are always
    removed. With ``null_sentinel_for_defaults``, a defaulted field additionally
    accepts ``null`` as a sentinel meaning "use the Python default" — only enable
    this when the decode side resolves the sentinel before validation, as the tool
    pipeline does in ``_prepare_function_arguments``. Without it, the schema stays
    faithful: defaulted fields remain required and non-nullable, and the raw
    payload validates directly with pydantic.
    """
    if isinstance(model, TypeAdapter):
        schema = model.json_schema()
    else:
        schema = model.model_json_schema()

    return _ensure_strict_json_schema(
        schema, path=(), root=schema, null_sentinel_for_defaults=null_sentinel_for_defaults
    )


# from https://platform.openai.com/docs/guides/function-calling?api-mode=responses&strict-mode=disabled#strict-mode
# Strict mode
# Setting strict to true will ensure function calls reliably adhere to the function schema,
# instead of being best effort. We recommend always enabling strict mode.
#
# Under the hood, strict mode works by leveraging our structured outputs feature and therefore
# introduces a couple requirements:
#
# additionalProperties must be set to false for each object in the parameters.
# All fields in properties must be marked as required.
# You can denote optional fields by adding null as a type option (see example below).


def _ensure_strict_json_schema(
    json_schema: object,
    *,
    path: tuple[str, ...],
    root: dict[str, object],
    null_sentinel_for_defaults: bool,
) -> dict[str, Any]:
    """Mutates the given JSON schema to ensure it conforms to the `strict` standard
    that the API expects.
    """
    if not is_dict(json_schema):
        raise TypeError(f"Expected {json_schema} to be a dictionary; path={path}")

    defs = json_schema.get("$defs")
    if is_dict(defs):
        for def_name, def_schema in defs.items():
            defs[def_name] = _ensure_strict_json_schema(
                def_schema,
                path=(*path, "$defs", def_name),
                root=root,
                null_sentinel_for_defaults=null_sentinel_for_defaults,
            )

    definitions = json_schema.get("definitions")
    if is_dict(definitions):
        for definition_name, definition_schema in definitions.items():
            definitions[definition_name] = _ensure_strict_json_schema(
                definition_schema,
                path=(*path, "definitions", definition_name),
                root=root,
                null_sentinel_for_defaults=null_sentinel_for_defaults,
            )

    typ = json_schema.get("type")
    if typ == "object" and "additionalProperties" not in json_schema:
        json_schema["additionalProperties"] = False

    # object types
    # { 'type': 'object', 'properties': { 'a':  {...} } }
    properties = json_schema.get("properties")
    if is_dict(properties) and properties:
        json_schema["required"] = list(properties.keys())
        json_schema["properties"] = {
            key: _ensure_strict_json_schema(
                prop_schema,
                path=(*path, "properties", key),
                root=root,
                null_sentinel_for_defaults=null_sentinel_for_defaults,
            )
            for key, prop_schema in properties.items()
        }

    # arrays
    # { 'type': 'array', 'items': {...} }
    items = json_schema.get("items")
    if is_dict(items):
        json_schema["items"] = _ensure_strict_json_schema(
            items,
            path=(*path, "items"),
            root=root,
            null_sentinel_for_defaults=null_sentinel_for_defaults,
        )

    # unions (anyOf / oneOf)
    # Strip empty schema objects ({}) — they are JSON Schema's identity element
    # for anyOf (match anything) and cause OpenAI strict mode to reject the schema.
    # Common when Union[..., Any] or ForwardRef patterns produce bare {} entries.
    # Also convert oneOf → anyOf because OpenAI strict mode does not permit oneOf.
    # Pydantic emits oneOf for discriminated unions, but anyOf is semantically equivalent
    # for the LLM's purposes and is accepted by the API.
    for union_key in ("anyOf", "oneOf"):
        variants = json_schema.get(union_key)
        if is_list(variants):
            variants = [v for v in variants if v != {}]
            if len(variants) == 1:
                json_schema.update(
                    _ensure_strict_json_schema(
                        variants[0],
                        path=(*path, union_key, "0"),
                        root=root,
                        null_sentinel_for_defaults=null_sentinel_for_defaults,
                    )
                )
                json_schema.pop(union_key, None)
            elif len(variants) >= 2:
                json_schema.pop(union_key, None)
                json_schema["anyOf"] = [
                    _ensure_strict_json_schema(
                        variant,
                        path=(*path, "anyOf", str(i)),
                        root=root,
                        null_sentinel_for_defaults=null_sentinel_for_defaults,
                    )
                    for i, variant in enumerate(variants)
                ]
            else:
                json_schema.pop(union_key, None)

    # intersections
    all_of = json_schema.get("allOf")
    if is_list(all_of):
        if len(all_of) == 1:
            json_schema.update(
                _ensure_strict_json_schema(
                    all_of[0],
                    path=(*path, "allOf", "0"),
                    root=root,
                    null_sentinel_for_defaults=null_sentinel_for_defaults,
                )
            )
            json_schema.pop("allOf")
        else:
            json_schema["allOf"] = [
                _ensure_strict_json_schema(
                    entry,
                    path=(*path, "allOf", str(i)),
                    root=root,
                    null_sentinel_for_defaults=null_sentinel_for_defaults,
                )
                for i, entry in enumerate(all_of)
            ]

    # popped before the default handling below so a wrapped schema doesn't retain them
    json_schema.pop("title", None)
    json_schema.pop("discriminator", None)

    # strict mode doesn't support default
    if "default" in json_schema:
        json_schema.pop("default", None)

        # Strict schemas require all fields, but LLMs cannot see or apply Python defaults.
        # For tool schemas, let the field additionally accept null as a sentinel; tool
        # preparation (_prepare_function_arguments) swaps a returned null back for the
        # field's default. Response formats stay faithful: the model must produce a value.
        if null_sentinel_for_defaults:
            _add_null_sentinel(json_schema)

    # we can't use `$ref`s if there are also other properties defined, e.g.
    # `{"$ref": "...", "description": "my description"}`
    #
    # so we unravel the ref
    # `{"type": "string", "description": "my description"}`
    ref = json_schema.get("$ref")
    if ref and has_more_than_n_keys(json_schema, 1):
        assert isinstance(ref, str), f"Received non-string $ref - {ref}"

        resolved = resolve_ref(root=root, ref=ref)
        if not is_dict(resolved):
            raise ValueError(
                f"Expected `$ref: {ref}` to resolved to a dictionary but got {resolved}"
            )

        merged_enum: list[object] | None = None
        resolved_enum = resolved.get("enum")
        sibling_enum = json_schema.get("enum")
        if is_list(resolved_enum) and is_list(sibling_enum):
            merged_enum = _intersect_enums(resolved_enum, sibling_enum)

        # properties from the json schema take priority over the ones on the `$ref`
        json_schema.update({**resolved, **json_schema})
        if merged_enum is not None:
            json_schema["enum"] = merged_enum
        json_schema.pop("$ref")
        # Since the schema expanded from `$ref` might not have `additionalProperties: false` applied,  # noqa: E501
        # we call `_ensure_strict_json_schema` again to fix the inlined schema and ensure it's valid.  # noqa: E501
        return _ensure_strict_json_schema(
            json_schema, path=path, root=root, null_sentinel_for_defaults=null_sentinel_for_defaults
        )

    # simplify nullable unions (“anyOf” or “oneOf”)
    for union_key in ("anyOf", "oneOf"):
        variants = json_schema.get(union_key)
        if is_list(variants) and len(variants) == 2 and {"type": "null"} in variants:
            # pick out the non-null branch
            non_null = next(
                (item for item in variants if item != {"type": "null"}),
                None,
            )
            assert is_dict(non_null)

            # A nullable type still cannot satisfy a non-null const constraint.
            if "type" not in non_null or "const" in non_null:
                continue

            t = non_null["type"]
            simplified = dict(non_null)
            if isinstance(t, str):
                simplified["type"] = [t, "null"]
            elif is_list(t) and "null" not in t:
                simplified["type"] = [*t, "null"]
            enum = simplified.get("enum")
            if is_list(enum):
                if None not in enum:
                    # the list is shared with the `$defs` entry this branch was expanded from
                    enum = [*enum, None]
                outer_enum = json_schema.get("enum")
                if is_list(outer_enum):
                    enum = _intersect_enums(enum, outer_enum)
                simplified["enum"] = enum

            json_schema = {
                k: v for k, v in json_schema.items() if k not in ("anyOf", "oneOf")
            } | simplified
            break

    return json_schema


def _add_null_sentinel(json_schema: dict[str, Any]) -> None:
    """Make a defaulted field additionally accept ``null``, preserving its original
    constraints.

    Appending ``"null"`` to a bare ``type`` only works when the schema has a direct type
    and no value constraints. Enums, unions (``anyOf``), and ``$ref``-ed models need a full
    null branch instead, otherwise the wire schema either contradicts itself or never
    advertises the sentinel at all. A ``const`` gets no sentinel at all.
    """
    typ = json_schema.get("type")
    if typ == "null" or (is_list(typ) and "null" in typ):
        return  # already nullable via type

    # A const has exactly one legal value, so a null branch adds nothing and contradicts it.
    # It must also stay non-nullable: with `discriminator` stripped, the const a variant pins
    # on its tag field is all that resolves a discriminated union.
    if "const" in json_schema:
        return

    for union_key in ("anyOf", "oneOf"):
        variants = json_schema.get(union_key)
        if is_list(variants):
            if not any(variant == {"type": "null"} for variant in variants):
                variants.append({"type": "null"})
            return

    has_enum = "enum" in json_schema
    if isinstance(typ, str) and not has_enum:
        json_schema["type"] = [typ, "null"]
        return
    if is_list(typ) and not has_enum:
        json_schema["type"] = [*typ, "null"]
        return

    # enum / $ref / allOf: wrap so null is a valid instance without violating
    # the original constraints. An empty schema already accepts null — leave it.
    inner = dict(json_schema)
    if not inner:
        return
    json_schema.clear()
    if "$ref" in inner and len(inner) > 1:
        # strict mode forbids siblings on $ref (but allows them on anyOf), so keep
        # the siblings (e.g. description) on the wrapper and the ref alone inside
        json_schema.update(inner)
        json_schema["anyOf"] = [{"$ref": json_schema.pop("$ref")}, {"type": "null"}]
    else:
        json_schema["anyOf"] = [inner, {"type": "null"}]


def resolve_ref(*, root: dict[str, object], ref: str) -> object:
    if not ref.startswith("#/"):
        raise ValueError(f"Unexpected $ref format {ref!r}; Does not start with #/")

    path = ref[2:].split("/")
    resolved = root
    for key in path:
        value = resolved[key]
        assert is_dict(value), (
            f"encountered non-dictionary entry while resolving {ref} - {resolved}"
        )
        resolved = value

    return resolved


def _json_value_equal(a: object, b: object) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_value_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_value_equal(a[k], b[k]) for k in a)
    return a == b


def _intersect_enums(first: list[object], second: list[object]) -> list[object]:
    result: list[object] = []
    for item in first:
        if any(_json_value_equal(item, other) for other in second) and not any(
            _json_value_equal(item, seen) for seen in result
        ):
            result.append(item)
    return result


def is_dict(obj: object) -> TypeGuard[dict[str, object]]:
    # just pretend that we know there are only `str` keys
    # as that check is not worth the performance cost
    return isinstance(obj, dict)


def is_list(obj: object) -> TypeGuard[list[object]]:
    return isinstance(obj, list)


def has_more_than_n_keys(obj: dict[str, object], n: int) -> bool:
    i = 0
    for _ in obj.keys():
        i += 1
        if i > n:
            return True
    return False
