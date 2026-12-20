from __future__ import annotations

import copy
import math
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
_METADATA_KEYWORDS = _ANNOTATION_KEYWORDS | {"title", "discriminator"}
_NON_SCHEMA_KEYS = frozenset({"$defs", "definitions", "default", "examples", "enum", "const"})
_UPPER_INT_BOUNDS = ("maxLength", "maxItems", "maxProperties")
_LOWER_INT_BOUNDS = ("minLength", "minItems", "minProperties")
_NUMERIC_BOUND_KEYS = frozenset({"minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum"})
_UNSET = object()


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
                    merged = _merge_ref_with_siblings(variant, json_schema)
                    json_schema.clear()
                    json_schema.update(merged)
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

    # intersections (OpenAI strict mode forbids `allOf`, so fold entries into one schema)
    all_of = json_schema.get("allOf")
    if is_list(all_of):
        json_schema.pop("allOf")
        merged_all_of: dict[str, Any] = {}
        for i, raw_entry in enumerate(all_of):
            entry = _ensure_strict_json_schema(
                raw_entry,
                path=(*path, "allOf", str(i)),
                root=root,
                null_sentinel_for_defaults=null_sentinel_for_defaults,
                resolving_refs=resolving_refs,
            )
            merged_all_of = (
                _merge_ref_with_siblings(merged_all_of, entry) if merged_all_of else entry
            )
        if merged_all_of:
            merged_node = _merge_ref_with_siblings(merged_all_of, json_schema)
            json_schema.clear()
            json_schema.update(merged_node)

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
            # reference cycle. Strict mode forbids siblings on `$ref` itself and forbids
            # `allOf`. Annotation-only siblings can live on a single-branch `anyOf`
            # wrapper around the bare `$ref`; constraining siblings cannot be represented
            # faithfully in OpenAI strict mode without `allOf`.
            json_schema.pop("$ref")
            if json_schema.get("anyOf") == [{"$ref": ref}]:
                json_schema.pop("anyOf")
            constraining = sorted(
                k
                for k in json_schema
                if k not in _ANNOTATION_KEYWORDS and k not in ("$defs", "definitions")
            )
            if constraining:
                raise ValueError(
                    f"Cannot represent recursive $ref {ref!r} with constraining sibling "
                    f"keywords {constraining} in strict JSON schema without allOf; path={path}"
                )
            json_schema["anyOf"] = [{"$ref": ref}]
        else:
            # Pop `$ref` before merging so a chained `$ref` inside `resolved` survives,
            # deep-copy `resolved` so inlining never mutates or aliases `$defs`, and
            # intersect duplicate constraints rather than letting siblings loosen them.
            json_schema.pop("$ref")
            merged = _merge_ref_with_siblings(copy.deepcopy(resolved), json_schema)
            json_schema.clear()
            json_schema.update(merged)
            # Since the schema expanded from `$ref` might not have `additionalProperties: false` applied,  # noqa: E501
            # we call `_ensure_strict_json_schema` again to fix the inlined schema and ensure it's valid.  # noqa: E501
            json_schema = _ensure_strict_json_schema(
                json_schema,
                path=path,
                root=root,
                null_sentinel_for_defaults=null_sentinel_for_defaults,
                resolving_refs=resolving_refs | {ref},
            )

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

    if (json_schema.keys() - {"anyOf", "oneOf"}) <= _ANNOTATION_KEYWORDS:
        for union_key in ("anyOf", "oneOf"):
            variants = json_schema.get(union_key)
            if is_list(variants):
                if not any(variant == {"type": "null"} for variant in variants):
                    variants.append({"type": "null"})
                return

    has_complex = any(k in json_schema for k in ("enum", "anyOf", "oneOf", "allOf", "$ref"))
    if isinstance(typ, str) and not has_complex:
        json_schema["type"] = [typ, "null"]
        return
    if is_list(typ) and not has_complex:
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


def _is_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _merge_ref_with_siblings(resolved: dict[str, Any], siblings: dict[str, Any]) -> dict[str, Any]:
    """Merge a resolved schema with sibling keywords while intersecting constraints."""
    merged: dict[str, Any] = {}

    for key in dict.fromkeys([*resolved, *siblings]):
        if key in _NUMERIC_BOUND_KEYS or key in ("type", "const", "enum"):
            continue
        in_r, in_s = key in resolved, key in siblings
        if key in _METADATA_KEYWORDS:
            merged[key] = copy.deepcopy(siblings[key] if in_s else resolved[key])
        elif key in _UPPER_INT_BOUNDS or key in _LOWER_INT_BOUNDS:
            vals = [s[key] for s in (resolved, siblings) if key in s]
            for v in vals:
                if not (isinstance(v, int) and not isinstance(v, bool) and v >= 0):
                    raise ValueError(f"Invalid {key!r} bound: {v!r}")
            merged[key] = min(vals) if key in _UPPER_INT_BOUNDS else max(vals)
        elif in_r and in_s:
            if not _json_equal(resolved[key], siblings[key]):
                raise ValueError(
                    f"Cannot merge conflicting {key!r} constraints without allOf: "
                    f"{resolved[key]!r} vs {siblings[key]!r}"
                )
            merged[key] = copy.deepcopy(resolved[key])
        else:
            merged[key] = copy.deepcopy(siblings[key] if in_s else resolved[key])

    # Type intersection (`number` & `integer` -> `integer`).
    if "type" in resolved and "type" in siblings:
        merged["type"] = _intersect_types(resolved["type"], siblings["type"])
    elif "type" in resolved or "type" in siblings:
        merged["type"] = copy.deepcopy(resolved["type"] if "type" in resolved else siblings["type"])

    # Numeric bounds (stricter value wins; exclusive beats inclusive on ties).
    lowers: list[tuple[int | float, bool]] = []
    uppers: list[tuple[int | float, bool]] = []
    for side in (resolved, siblings):
        for key, excl, bucket in (
            ("minimum", False, lowers),
            ("exclusiveMinimum", True, lowers),
            ("maximum", False, uppers),
            ("exclusiveMaximum", True, uppers),
        ):
            if key in side:
                if not _is_number(side[key]):
                    raise ValueError(f"Invalid {key!r} bound: {side[key]!r}")
                bucket.append((side[key], excl))
    lower = max(lowers, key=lambda x: (x[0], 1 if x[1] else 0)) if lowers else None
    upper = min(uppers, key=lambda x: (x[0], 0 if x[1] else 1)) if uppers else None
    if lower is not None:
        merged["exclusiveMinimum" if lower[1] else "minimum"] = lower[0]
    if upper is not None:
        merged["exclusiveMaximum" if upper[1] else "maximum"] = upper[0]

    # Reject impossible merged bounds.
    for lo_k, hi_k in zip(_LOWER_INT_BOUNDS, _UPPER_INT_BOUNDS, strict=True):
        if lo_k in merged and hi_k in merged and merged[lo_k] > merged[hi_k]:
            raise ValueError(f"Impossible bounds: {lo_k}={merged[lo_k]} > {hi_k}={merged[hi_k]}")
    if lower is not None and upper is not None:
        if lower[0] > upper[0] or (lower[0] == upper[0] and (lower[1] or upper[1])):
            raise ValueError(f"Empty numeric range between {lower} and {upper}")
        if merged.get("type") == "integer":
            min_i = math.floor(lower[0]) + 1 if lower[1] else math.ceil(lower[0])
            max_i = math.ceil(upper[0]) - 1 if upper[1] else math.floor(upper[0])
            if min_i > max_i:
                raise ValueError(f"No integer satisfies range between {lower} and {upper}")

    # const / enum intersection using exact JSON equality (bool != int).
    const_val: object = _UNSET
    if "const" in resolved and "const" in siblings:
        if not _json_equal(resolved["const"], siblings["const"]):
            raise ValueError(
                f"Conflicting const values: {resolved['const']!r} vs {siblings['const']!r}"
            )
        r_const = resolved["const"]
        const_val = copy.deepcopy(
            r_const
            if isinstance(r_const, int) and not isinstance(r_const, bool)
            else siblings["const"]
        )
    elif "const" in resolved or "const" in siblings:
        const_val = copy.deepcopy(resolved["const"] if "const" in resolved else siblings["const"])

    if const_val is not _UNSET:
        for side in (resolved, siblings):
            if "enum" in side and is_list(side["enum"]):
                if not any(_json_equal(const_val, item) for item in side["enum"]):
                    raise ValueError(f"const {const_val!r} is not allowed by enum {side['enum']!r}")
        if not _value_matches_schema(const_val, merged):
            raise ValueError(f"const {const_val!r} violates merged constraints")
        merged["const"] = const_val
    elif "enum" in resolved or "enum" in siblings:
        if "enum" in resolved and "enum" in siblings:
            ea, eb = resolved["enum"], siblings["enum"]
            if not is_list(ea) or not is_list(eb):
                raise ValueError("Expected enum to be a list")
            candidates: list[object] = []
            for v in ea:
                if any(_json_equal(v, u) for u in eb) and not any(
                    _json_equal(v, c) for c in candidates
                ):
                    candidates.append(copy.deepcopy(v))
        else:
            raw_enum = resolved["enum"] if "enum" in resolved else siblings["enum"]
            if not is_list(raw_enum):
                raise ValueError("Expected enum to be a list")
            candidates = copy.deepcopy(raw_enum)
        filtered = [v for v in candidates if _value_matches_schema(v, merged)]
        if not filtered:
            raise ValueError("Merged enum constraints have no valid values")
        merged["enum"] = filtered

    return merged


def _intersect_types(a_type: object, b_type: object) -> str | list[str]:
    a_list = [a_type] if isinstance(a_type, str) else list(a_type) if is_list(a_type) else None
    b_list = [b_type] if isinstance(b_type, str) else list(b_type) if is_list(b_type) else None
    if a_list is None or b_list is None:
        raise ValueError(f"Invalid type constraint: {a_type!r}, {b_type!r}")
    common: list[str] = []
    for t1 in a_list:
        for t2 in b_list:
            if not isinstance(t1, str) or not isinstance(t2, str):
                raise ValueError(f"Invalid type entry: {t1!r}, {t2!r}")
            t = t1 if t1 == t2 else ("integer" if {t1, t2} == {"integer", "number"} else None)
            if t is not None and t not in common:
                common.append(t)
    if "number" in common and "integer" in common:
        common.remove("integer")
    if not common:
        raise ValueError(f"Incompatible type constraints: {a_type!r} and {b_type!r}")
    return common[0] if len(common) == 1 else common


def _json_equal(a: object, b: object) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    return bool(a == b)


def _value_matches_schema(value: object, schema: dict[str, Any]) -> bool:
    typ = schema.get("type")
    types = [typ] if isinstance(typ, str) else typ if is_list(typ) else None
    if types is not None:
        is_num = _is_number(value)
        checks = {
            "null": value is None,
            "boolean": isinstance(value, bool),
            "integer": is_num
            and (isinstance(value, int) or (isinstance(value, float) and value.is_integer())),
            "number": is_num,
            "string": isinstance(value, str),
            "array": isinstance(value, list),
            "object": isinstance(value, dict),
        }
        if not any(checks.get(t, True) for t in types if isinstance(t, str)):
            return False
    if isinstance(value, str):
        if ("minLength" in schema and len(value) < schema["minLength"]) or (
            "maxLength" in schema and len(value) > schema["maxLength"]
        ):
            return False
    if _is_number(value):
        if (
            ("minimum" in schema and value < schema["minimum"])
            or ("exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"])
            or ("maximum" in schema and value > schema["maximum"])
            or ("exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"])
        ):
            return False
    return True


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
