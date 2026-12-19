from __future__ import annotations

import copy
from collections.abc import Iterator
from typing import Any, TypeGuard, TypeVar

from pydantic import BaseModel, TypeAdapter

_T = TypeVar("_T")

# Pure JSON Schema annotation keywords that carry metadata without constraining
# accepted values. Safe to hoist from a single-ref `anyOf` branch onto an enclosing
# nullable `anyOf` wrapper.
_ANNOTATION_KEYWORDS = frozenset(
    {"description", "examples", "deprecated", "readOnly", "writeOnly", "$comment"}
)
_NON_SCHEMA_KEYS = frozenset({"$defs", "definitions", "default", "examples", "enum", "const"})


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
    resolving_refs: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Mutates the given JSON schema to ensure it conforms to the `strict` standard
    that the API expects.
    """
    if not is_dict(json_schema):
        raise TypeError(f"Expected {json_schema} to be a dictionary; path={path}")

    defs = json_schema.get("$defs")
    if is_dict(defs):
        for def_name, def_schema in list(defs.items()):
            def_path = (*path, "$defs", def_name)
            def_ref = _path_to_ref(def_path)
            defs[def_name] = _ensure_strict_json_schema(
                def_schema,
                path=def_path,
                root=root,
                null_sentinel_for_defaults=null_sentinel_for_defaults,
                resolving_refs=frozenset({def_ref}) if not path else resolving_refs | {def_ref},
            )

    definitions = json_schema.get("definitions")
    if is_dict(definitions):
        for definition_name, definition_schema in list(definitions.items()):
            def_path = (*path, "definitions", definition_name)
            def_ref = _path_to_ref(def_path)
            definitions[definition_name] = _ensure_strict_json_schema(
                definition_schema,
                path=def_path,
                root=root,
                null_sentinel_for_defaults=null_sentinel_for_defaults,
                resolving_refs=frozenset({def_ref}) if not path else resolving_refs | {def_ref},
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
                resolving_refs=resolving_refs,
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
            resolving_refs=resolving_refs,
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
            original_len = len(variants)
            variants = [v for v in variants if v != {}]
            if len(variants) == 1:
                variant = _ensure_strict_json_schema(
                    variants[0],
                    path=(*path, union_key, "0"),
                    root=root,
                    null_sentinel_for_defaults=null_sentinel_for_defaults,
                    resolving_refs=resolving_refs,
                )
                # Keep a single-ref `anyOf` wrapper intact when it carries surviving
                # sibling metadata (e.g. `{"anyOf": [{"$ref": ...}], "description": "..."}`) —
                # unwrapping it would re-attach siblings to `$ref`, which strict mode forbids
                # and would trigger redundant expansion on recursive definitions.
                if (
                    union_key == "anyOf"
                    and original_len == 1
                    and "$ref" in variant
                    and any(
                        k not in ("anyOf", "title", "discriminator", "default") for k in json_schema
                    )
                ):
                    json_schema["anyOf"] = [variant]
                else:
                    json_schema.pop(union_key, None)
                    json_schema.update(variant)
            elif len(variants) >= 2:
                json_schema.pop(union_key, None)
                json_schema["anyOf"] = [
                    _ensure_strict_json_schema(
                        variant,
                        path=(*path, "anyOf", str(i)),
                        root=root,
                        null_sentinel_for_defaults=null_sentinel_for_defaults,
                        resolving_refs=resolving_refs,
                    )
                    for i, variant in enumerate(variants)
                ]
            else:
                json_schema.pop(union_key, None)

    # intersections
    all_of = json_schema.get("allOf")
    if is_list(all_of):
        if len(all_of) == 1:
            entry = _ensure_strict_json_schema(
                all_of[0],
                path=(*path, "allOf", "0"),
                root=root,
                null_sentinel_for_defaults=null_sentinel_for_defaults,
                resolving_refs=resolving_refs,
            )
            json_schema.pop("allOf")
            json_schema.update(entry)
        else:
            json_schema["allOf"] = [
                _ensure_strict_json_schema(
                    entry,
                    path=(*path, "allOf", str(i)),
                    root=root,
                    null_sentinel_for_defaults=null_sentinel_for_defaults,
                    resolving_refs=resolving_refs,
                )
                for i, entry in enumerate(all_of)
            ]

    # popped before the default handling below so a wrapped schema doesn't retain them
    json_schema.pop("title", None)
    json_schema.pop("discriminator", None)

    # strict mode doesn't support default
    deferred_null_sentinel = False
    if "default" in json_schema:
        json_schema.pop("default", None)

        # Strict schemas require all fields, but LLMs cannot see or apply Python defaults.
        # For tool schemas, let the field additionally accept null as a sentinel; tool
        # preparation (_prepare_function_arguments) swaps a returned null back for the
        # field's default. Response formats stay faithful: the model must produce a value.
        if null_sentinel_for_defaults:
            # If `$ref` carries constraining siblings (e.g. `anyOf` / `allOf`), resolve
            # the `$ref` intersection first so the null sentinel wraps the entire
            # constrained schema rather than breaking nullability or dropping siblings.
            if "$ref" in json_schema and not (
                (json_schema.keys() - {"$ref"}) <= _ANNOTATION_KEYWORDS
            ):
                deferred_null_sentinel = True
            else:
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

        if _ref_reaches_any(root=root, ref=ref, targets=resolving_refs):
            # Inlining a recursive `$ref` would recurse infinitely or create a Python
            # reference cycle. Strict mode forbids siblings on `$ref` itself; when no
            # `anyOf` sibling is present, wrap the bare `$ref` in `anyOf`. When an
            # `anyOf` sibling already exists, preserve the intersection in `allOf` so
            # none of the original union constraints are dropped.
            json_schema.pop("$ref")
            existing_any_of = json_schema.pop("anyOf", None)
            if is_list(existing_any_of) and existing_any_of != [{"$ref": ref}]:
                existing_all_of = json_schema.get("allOf")
                intersection: list[object] = (
                    list(existing_all_of) if is_list(existing_all_of) else []
                )
                intersection.append({"$ref": ref})
                intersection.append({"anyOf": existing_any_of})
                json_schema["allOf"] = intersection
            else:
                json_schema["anyOf"] = [{"$ref": ref}]
        else:
            # Pop `$ref` before merging so a chained `$ref` inside `resolved` survives,
            # and deep-copy `resolved` so inlining never mutates or aliases `$defs`.
            json_schema.pop("$ref")
            # properties from the json schema take priority over the ones on the `$ref`
            json_schema.update({**copy.deepcopy(resolved), **json_schema})
            # Since the schema expanded from `$ref` might not have `additionalProperties: false` applied,  # noqa: E501
            # we call `_ensure_strict_json_schema` again to fix the inlined schema and ensure it's valid.  # noqa: E501
            inlined = _ensure_strict_json_schema(
                json_schema,
                path=path,
                root=root,
                null_sentinel_for_defaults=null_sentinel_for_defaults,
                resolving_refs=resolving_refs | {ref},
            )
            if deferred_null_sentinel:
                _add_null_sentinel(inlined)
            return inlined

    if deferred_null_sentinel:
        _add_null_sentinel(json_schema)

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

            # Flatten a single-ref `anyOf` wrapper (from a recursive `$ref` with
            # annotation metadata like `description`) into the enclosing nullable union
            # when its annotations don't collide with keys already on the outer union.
            inner_any_of = non_null.get("anyOf")
            if (
                is_list(inner_any_of)
                and len(inner_any_of) == 1
                and is_dict(inner_any_of[0])
                and "$ref" in inner_any_of[0]
                and len(inner_any_of[0]) == 1
            ):
                siblings = {k: v for k, v in non_null.items() if k != "anyOf"}
                if siblings.keys() <= _ANNOTATION_KEYWORDS and not any(
                    k in json_schema for k in siblings
                ):
                    json_schema.update(siblings)
                    json_schema[union_key] = [
                        inner_any_of[0] if item is non_null else item for item in variants
                    ]
                    break

            # A nullable type still cannot satisfy a non-null const or combinator/$ref constraint.
            if "type" not in non_null or any(
                k in non_null for k in ("const", "anyOf", "oneOf", "allOf", "$ref")
            ):
                continue

            t = non_null["type"]
            non_null["type"] = [t, "null"] if isinstance(t, str) else t
            enum = non_null.get("enum")
            if is_list(enum):
                # the list is shared with the `$defs` entry this branch was expanded from
                non_null["enum"] = [*enum, None]

            json_schema = {
                k: v for k, v in json_schema.items() if k not in ("anyOf", "oneOf")
            } | non_null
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

    if "$ref" not in json_schema and "allOf" not in json_schema:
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
    if "$ref" in inner and len(inner) > 1 and (inner.keys() - {"$ref"}) <= _ANNOTATION_KEYWORDS:
        # strict mode forbids siblings on $ref (but allows them on anyOf), so keep
        # annotation-only siblings (e.g. description) on the wrapper and the ref alone inside
        json_schema.update(inner)
        json_schema["anyOf"] = [{"$ref": json_schema.pop("$ref")}, {"type": "null"}]
    else:
        json_schema["anyOf"] = [inner, {"type": "null"}]


def _path_to_ref(path: tuple[str, ...]) -> str:
    return "#/" + "/".join(segment.replace("~", "~0").replace("/", "~1") for segment in path)


def _iter_refs(node: object) -> Iterator[str]:
    if is_dict(node):
        ref = node.get("$ref")
        if isinstance(ref, str):
            yield ref
        for key, value in node.items():
            if key == "$ref" or key in _NON_SCHEMA_KEYS:
                continue
            if key in ("properties", "patternProperties", "dependentSchemas") and is_dict(value):
                for subschema in value.values():
                    yield from _iter_refs(subschema)
            else:
                yield from _iter_refs(value)
    elif is_list(node):
        for item in node:
            yield from _iter_refs(item)


def _ref_reaches_any(
    *,
    root: dict[str, object],
    ref: str,
    targets: frozenset[str],
) -> bool:
    """Return whether resolving ``ref`` directly or transitively reaches any ref in ``targets``."""
    if not targets:
        return False
    if ref in targets:
        return True

    visited: set[str] = {ref}
    stack: list[str] = [ref]
    while stack:
        current = stack.pop()
        try:
            resolved = resolve_ref(root=root, ref=current)
        except (KeyError, ValueError, AssertionError):
            continue
        for next_ref in _iter_refs(resolved):
            if next_ref in targets:
                return True
            if next_ref.startswith("#/") and next_ref not in visited:
                visited.add(next_ref)
                stack.append(next_ref)
    return False


def resolve_ref(*, root: dict[str, object], ref: str) -> object:
    if not ref.startswith("#/"):
        raise ValueError(f"Unexpected $ref format {ref!r}; Does not start with #/")

    path = [segment.replace("~1", "/").replace("~0", "~") for segment in ref[2:].split("/")]
    resolved = root
    for key in path:
        value = resolved[key]
        assert is_dict(value), (
            f"encountered non-dictionary entry while resolving {ref} - {resolved}"
        )
        resolved = value

    return resolved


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
