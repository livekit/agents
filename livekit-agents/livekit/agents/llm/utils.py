from __future__ import annotations

import asyncio
import base64
import bisect
import copy
import inspect
import json
import re
import threading
import types
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

import json_repair
import pydantic
from pydantic import BaseModel, TypeAdapter, create_model
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined, from_json
from typing_extensions import TypeVar

from livekit import rtc
from livekit.agents.telemetry.trace_types import ATTR_LK_ERROR

from ..log import logger
from ..utils import images
from . import _strict
from .chat_context import ChatContext, ImageContent
from .tool_context import FunctionTool, RawFunctionTool, ToolError, _BaseFunctionTool

if TYPE_CHECKING:
    from ..voice.events import RunContext
    from .chat_context import FunctionCall, FunctionCallOutput
    from .llm import FunctionToolCall
    from .tool_context import ToolContext

THINK_TAG_START = "<think>"
THINK_TAG_END = "</think>"


def _compute_lcs(old_ids: list[str], new_ids: list[str]) -> list[str]:
    """
    Get the longest common subsequence of IDs (in order) that appear in both
    old_ids and new_ids.
    """
    lcs_ids = _compute_unique_ids_lcs(old_ids, new_ids)
    if lcs_ids is not None:
        return lcs_ids

    # Standard dynamic-programming LCS, O(n*m), for IDs that repeat.
    n, m = len(old_ids), len(new_ids)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    # Fill DP table
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if old_ids[i - 1] == new_ids[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    # Backtrack to find the actual LCS sequence
    lcs_ids = []
    i, j = n, m
    while i > 0 and j > 0:
        if old_ids[i - 1] == new_ids[j - 1]:
            lcs_ids.append(old_ids[i - 1])
            i -= 1
            j -= 1
        elif dp[i - 1][j] > dp[i][j - 1]:
            i -= 1
        else:
            j -= 1

    return list(reversed(lcs_ids))


def _compute_unique_ids_lcs(old_ids: list[str], new_ids: list[str]) -> list[str] | None:
    """
    LCS in O(n log n) when neither list repeats an ID, else None.

    Without repeats, the LCS is the longest increasing subsequence of the
    positions in new_ids, taken in the order of old_ids.
    """
    new_index = {item_id: i for i, item_id in enumerate(new_ids)}
    if len(new_index) != len(new_ids) or len(set(old_ids)) != len(old_ids):
        return None

    positions = [new_index[item_id] for item_id in old_ids if item_id in new_index]
    # tails[k] is the smallest last position of an increasing run of length
    # k + 1, and tail_at[k] is the index in `positions` that ends that run
    tails: list[int] = []
    tail_at: list[int] = []
    previous = [-1] * len(positions)
    for at, position in enumerate(positions):
        k = bisect.bisect_left(tails, position)
        if k:
            previous[at] = tail_at[k - 1]
        if k == len(tails):
            tails.append(position)
            tail_at.append(at)
        else:
            tails[k] = position
            tail_at[k] = at

    lcs_ids: list[str] = []
    at = tail_at[-1] if tail_at else -1
    while at != -1:
        lcs_ids.append(new_ids[positions[at]])
        at = previous[at]
    return list(reversed(lcs_ids))


@dataclass
class DiffOps:
    to_remove: list[str]
    to_create: list[
        tuple[str | None, str]
    ]  # (previous_item_id, id), if previous_item_id is None, add to the root
    to_update: list[
        tuple[str | None, str]
    ]  # (previous_item_id, id), the items with the same id but different content


def compute_chat_ctx_diff(old_ctx: ChatContext, new_ctx: ChatContext) -> DiffOps:
    """Computes the minimal list of create/remove operations to transform old_ctx into new_ctx."""
    # TODO(theomonnom): Make ChatMessage hashable and also add update ops

    old_ids = [m.id for m in old_ctx.items]
    new_ids = [m.id for m in new_ctx.items]

    lcs_ids = set(_compute_lcs(old_ids, new_ids))
    old_ctx_by_id = {item.id: item for item in old_ctx.items}

    to_remove = [msg.id for msg in old_ctx.items if msg.id not in lcs_ids]
    to_create: list[tuple[str | None, str]] = []
    to_update: list[tuple[str | None, str]] = []

    prev_id: str | None = None  # None means root
    for new_msg in new_ctx.items:
        if new_msg.id not in lcs_ids:
            to_create.append((prev_id, new_msg.id))
        else:
            # check if the content is different
            old_msg = old_ctx_by_id[new_msg.id]
            if new_msg.type == "message" and old_msg.type == "message":
                if new_msg.raw_text_content != old_msg.raw_text_content:
                    to_update.append((prev_id, new_msg.id))
                # TODO: check other content types

        prev_id = new_msg.id

    return DiffOps(to_remove=to_remove, to_create=to_create, to_update=to_update)


def is_context_type(ty: type, *, allow_subclasses: bool = False) -> bool:
    from ..voice.events import RunContext

    origin = get_origin(ty)

    if not allow_subclasses:
        return ty is RunContext or origin is RunContext

    if origin is not None:
        try:
            return issubclass(origin, RunContext)
        except TypeError:
            return False

    try:
        return issubclass(ty, RunContext)
    except TypeError:
        return False


@dataclass
class SerializedImage:
    inference_detail: str
    mime_type: str | None
    data_bytes: bytes | None = None
    external_url: str | None = None


def serialize_image(image: ImageContent, *, use_cache: bool = True) -> SerializedImage:
    cache_key = "serialized_image"  # TODO(long): use hash of encoding options if available
    if use_cache and cache_key in image._cache:
        return cast(SerializedImage, image._cache[cache_key])

    serialized_image: SerializedImage
    if isinstance(image.image, str):
        if image.image.startswith("data:"):
            header, b64_data = image.image.split(",", 1)
            encoded_data = base64.b64decode(b64_data)
            header_mime = header.split(";")[0].split(":")[1]
            if image.mime_type and image.mime_type != header_mime:
                logger.warning(
                    "provided image MIME type differs from the data URL; using the provided type",
                    extra={"provided_mime_type": image.mime_type, "url_mime_type": header_mime},
                )
                mime_type = image.mime_type
            else:
                mime_type = header_mime
            supported_types = {"image/jpeg", "image/png", "image/webp", "image/gif"}
            if mime_type not in supported_types:
                raise ValueError(
                    f"Unsupported mime_type {mime_type}. Must be jpeg, png, webp, or gif"
                )

            serialized_image = SerializedImage(
                data_bytes=encoded_data,
                mime_type=mime_type,
                inference_detail=image.inference_detail,
            )
        else:
            serialized_image = SerializedImage(
                mime_type=image.mime_type,
                inference_detail=image.inference_detail,
                external_url=image.image,
            )

    elif isinstance(image.image, rtc.VideoFrame):
        opts = images.EncodeOptions()
        if image.inference_width and image.inference_height:
            opts.resize_options = images.ResizeOptions(
                width=image.inference_width,
                height=image.inference_height,
                strategy="scale_aspect_fit",
            )
        encoded_data = images.encode(image.image, opts)

        serialized_image = SerializedImage(
            data_bytes=encoded_data,
            mime_type="image/jpeg",
            inference_detail=image.inference_detail,
        )
    else:
        raise ValueError("Unsupported image type")

    if use_cache:
        image._cache[cache_key] = serialized_image
    return serialized_image


_JSON_SCALAR_TYPES = (str, int, float, bool, type(None))


def _copy_schema(value: Any) -> Any:
    """Return a mutation-isolated copy of a JSON-schema value."""
    value_type = type(value)
    if value_type is dict:
        return {k: _copy_schema(v) for k, v in value.items()}
    if value_type is list:
        return [_copy_schema(v) for v in value]
    if value_type in _JSON_SCALAR_TYPES:
        return value
    return copy.deepcopy(value)


def _safe_eq(a: Any, b: Any) -> bool:
    if a is b:
        return True
    try:
        return bool(a == b)
    except Exception:
        return False


@dataclass(frozen=True)
class _FuncFingerprint:
    name: str
    doc: str | None
    code: types.CodeType
    annotations: dict[str, Any] | None
    annotate_id: int | None
    defaults: tuple[Any, ...] | None
    kwdefaults: dict[str, Any] | None
    signature_override: inspect.Signature | None


@dataclass
class _ToolCacheEntry:
    fingerprint: _FuncFingerprint
    signature: inspect.Signature | None = None
    context_params: tuple[tuple[str, Any], ...] | None = None
    model: type[BaseModel] | None = None
    json_schema: dict[str, Any] | None = None
    strict_json_schema: dict[str, Any] | None = None


@dataclass(frozen=True)
class _ResponseFormatSchemaEntry:
    name: str
    annotations: dict[str, Any] | None
    annotate_id: int | None
    core_schema_id: int | None
    validator_id: int | None
    strict_schema: dict[str, Any]


_SCHEMA_CACHE_LOCK = threading.RLock()
_TOOL_CACHE: weakref.WeakKeyDictionary[Any, dict[bool, _ToolCacheEntry]] = (
    weakref.WeakKeyDictionary()
)
_RESPONSE_FORMAT_SCHEMA_CACHE: weakref.WeakKeyDictionary[type[Any], _ResponseFormatSchemaEntry] = (
    weakref.WeakKeyDictionary()
)


def _param_annotations(func: Callable[..., Any]) -> dict[str, Any] | None:
    annotations = getattr(func, "__annotations__", None)
    return (
        {k: v for k, v in annotations.items() if k != "return"}
        if isinstance(annotations, dict)
        else annotations
    )


def _strip_return_annotation(sig: inspect.Signature | None) -> inspect.Signature | None:
    if sig is None or sig.return_annotation is inspect.Signature.empty:
        return sig
    return sig.replace(return_annotation=inspect.Signature.empty)


def _standard_bound_signature(underlying: types.FunctionType) -> inspect.Signature:
    sig = inspect.signature(underlying)
    params = list(sig.parameters.values())[1:]
    return sig.replace(parameters=params, return_annotation=inspect.Signature.empty)


def _references_target(obj: Any, target: Any, seen: set[int] | None = None) -> bool:
    if obj is target:
        return True
    if type(obj) in _JSON_SCALAR_TYPES:
        return False
    if seen is None:
        seen = set()
    obj_id = id(obj)
    if obj_id in seen:
        return False
    seen.add(obj_id)

    if isinstance(obj, dict):
        return any(
            _references_target(k, target, seen) or _references_target(v, target, seen)
            for k, v in obj.items()
        )
    if isinstance(obj, (tuple, list, set, frozenset)):
        return any(_references_target(item, target, seen) for item in obj)

    origin = get_origin(obj)
    if origin is not None:
        return _references_target(origin, target, seen) or any(
            _references_target(arg, target, seen) for arg in get_args(obj)
        )

    if is_typed_dict(obj):
        return _references_target(getattr(obj, "__annotations__", None), target, seen)

    return False


def _make_func_fingerprint(
    func: Callable[..., Any], underlying: types.FunctionType
) -> _FuncFingerprint:
    annotate = getattr(func, "__annotate__", None)
    kwdefaults = underlying.__kwdefaults__
    return _FuncFingerprint(
        name=func.__name__,
        doc=func.__doc__,
        code=underlying.__code__,
        annotations=_param_annotations(func),
        annotate_id=id(annotate) if annotate is not None else None,
        defaults=underlying.__defaults__,
        kwdefaults=dict(kwdefaults) if isinstance(kwdefaults, dict) else kwdefaults,
        signature_override=_strip_return_annotation(getattr(func, "__signature__", None)),
    )


def _fingerprint_matches(
    fp: _FuncFingerprint,
    func: Callable[..., Any],
    underlying: types.FunctionType,
) -> bool:
    annotate = getattr(func, "__annotate__", None)
    sig_override = _strip_return_annotation(getattr(func, "__signature__", None))
    return (
        func.__name__ == fp.name
        and func.__doc__ == fp.doc
        and underlying.__code__ is fp.code
        and (id(annotate) if annotate is not None else None) == fp.annotate_id
        and _safe_eq(_param_annotations(func), fp.annotations)
        and _safe_eq(underlying.__defaults__, fp.defaults)
        and _safe_eq(underlying.__kwdefaults__, fp.kwdefaults)
        and _safe_eq(sig_override, fp.signature_override)
    )


def _has_standard_wrapper_metadata(
    func: _BaseFunctionTool[Any, Any, Any],
    underlying: types.FunctionType,
    *,
    is_bound: bool,
) -> bool:
    return (
        getattr(func, "__name__", None) == underlying.__name__
        and func.__doc__ == underlying.__doc__
        and getattr(func, "__annotate__", None) is getattr(underlying, "__annotate__", None)
        and _safe_eq(_param_annotations(func), _param_annotations(underlying))
        and (
            is_bound
            or _strip_return_annotation(getattr(func, "__signature__", None))
            == _strip_return_annotation(getattr(underlying, "__signature__", None))
        )
    )


def _resolve_tool_cache_target(
    func: Callable[..., Any],
) -> tuple[Any, bool, types.FunctionType] | None:
    if isinstance(func, _BaseFunctionTool):
        wrapped = func._func
        if isinstance(wrapped, types.FunctionType):
            underlying = wrapped
            is_bound = func._instance is not None
        elif (
            func._instance is None
            and isinstance(wrapped, types.MethodType)
            and isinstance(wrapped.__func__, types.FunctionType)
        ):
            underlying = wrapped.__func__
            is_bound = True
        else:
            return None
        if _has_standard_wrapper_metadata(func, underlying, is_bound=is_bound):
            return underlying, is_bound, underlying
        return func, False, underlying
    if isinstance(func, types.FunctionType):
        return func, False, func
    if isinstance(func, types.MethodType) and isinstance(func.__func__, types.FunctionType):
        return func.__func__, True, func.__func__
    return None


def _get_or_create_slot_entry(
    owner: Any,
    slot: bool,
    func: Callable[..., Any],
    underlying: types.FunctionType,
) -> _ToolCacheEntry:
    slots = _TOOL_CACHE.get(owner)
    if slots is not None:
        entry = slots.get(slot)
        if entry is not None and _fingerprint_matches(entry.fingerprint, func, underlying):
            return entry
    entry = _ToolCacheEntry(fingerprint=_make_func_fingerprint(func, underlying))
    if slots is None:
        _TOOL_CACHE[owner] = {slot: entry}
    else:
        slots[slot] = entry
    return entry


def _get_tool_cache_entry(func: Callable[..., Any]) -> _ToolCacheEntry | None:
    target = _resolve_tool_cache_target(func)
    if target is None:
        return None
    owner, slot, underlying = target
    with _SCHEMA_CACHE_LOCK:
        slots = _TOOL_CACHE.get(owner)
        if slots is not None:
            entry = slots.get(slot)
            if entry is not None and _fingerprint_matches(entry.fingerprint, func, underlying):
                return entry

        # Bound _BaseFunctionTool wrappers carry a per-instance __signature__; if a
        # caller replaced it with a custom signature, isolate that wrapper on its own
        # cache slot so it does not evict the shared (underlying, True) entry.
        if slot and owner is underlying and isinstance(func, _BaseFunctionTool):
            sig_override = _strip_return_annotation(getattr(func, "__signature__", None))
            expected_sig = (
                _standard_bound_signature(underlying)
                if func._instance is not None
                else _strip_return_annotation(getattr(underlying, "__signature__", None))
            )
            if not _safe_eq(sig_override, expected_sig):
                return _get_or_create_slot_entry(func, False, func, underlying)

        return _get_or_create_slot_entry(owner, slot, func, underlying)


def _inspect_tool_signature(
    func: Callable[..., Any],
) -> tuple[inspect.Signature, dict[str, Any], tuple[tuple[str, Any], ...]]:
    signature = inspect.signature(func)
    type_hints = get_type_hints(func, include_extras=True)
    context_params = tuple(
        (param_name, get_origin(type_hint) or type_hint)
        for param_name in signature.parameters
        if is_context_type((type_hint := type_hints[param_name]), allow_subclasses=True)
    )
    return signature, type_hints, context_params


def _build_pydantic_model_from_parts(
    func: Callable[..., Any],
    signature: inspect.Signature,
    type_hints: dict[str, Any],
) -> type[BaseModel]:
    from docstring_parser import parse_from_object

    fnc_names = func.__name__.split("_")
    fnc_name = "".join(x.capitalize() for x in fnc_names)
    model_name = fnc_name + "Args"

    docstring = parse_from_object(func)
    param_docs = {p.arg_name: p.description for p in docstring.params}

    # field_name -> (type, FieldInfo or default)
    fields: dict[str, Any] = {}

    for param_name, param in signature.parameters.items():
        type_hint = type_hints[param_name]

        if is_context_type(type_hint, allow_subclasses=True):
            continue

        default_value = param.default if param.default is not param.empty else ...
        field_info = FieldInfo.from_annotation(type_hint)

        if default_value is not ... and field_info.default is PydanticUndefined:
            field_info.default = default_value

        if field_info.description is None:
            field_info.description = param_docs.get(param_name)

        fields[param_name] = (field_info.annotation, field_info)

    return create_model(model_name, **fields)


def _get_or_build_tool_model(
    func: Callable[..., Any], entry: _ToolCacheEntry | None
) -> type[BaseModel]:
    if entry is not None and entry.model is not None:
        return entry.model

    signature, type_hints, context_params = _inspect_tool_signature(func)
    model = _build_pydantic_model_from_parts(func, signature, type_hints)
    if entry is not None:
        stripped_sig = _strip_return_annotation(signature)
        with _SCHEMA_CACHE_LOCK:
            if entry.model is None:
                entry.signature = stripped_sig
                entry.context_params = context_params
                entry.model = model
            return entry.model
    return model


def _get_tool_signature_and_context(
    func: Callable[..., Any], entry: _ToolCacheEntry | None = None
) -> tuple[inspect.Signature, tuple[tuple[str, Any], ...]]:
    if entry is None:
        entry = _get_tool_cache_entry(func)
    if entry is not None and entry.signature is not None and entry.context_params is not None:
        return entry.signature, entry.context_params

    signature, _, context_params = _inspect_tool_signature(func)
    stripped_sig = _strip_return_annotation(signature)
    assert stripped_sig is not None
    if entry is not None:
        with _SCHEMA_CACHE_LOCK:
            if entry.signature is None or entry.context_params is None:
                entry.signature = stripped_sig
                entry.context_params = context_params
            return entry.signature, entry.context_params
    return stripped_sig, context_params


def _get_tool_model_and_schema(
    func: Callable[..., Any], entry: _ToolCacheEntry | None = None
) -> tuple[type[BaseModel], dict[str, Any]]:
    if entry is None:
        entry = _get_tool_cache_entry(func)
    if entry is not None and entry.model is not None and entry.json_schema is not None:
        return entry.model, entry.json_schema

    model = _get_or_build_tool_model(func, entry)
    schema = model.model_json_schema()
    if entry is not None:
        with _SCHEMA_CACHE_LOCK:
            if entry.json_schema is None:
                entry.json_schema = schema
            return model, entry.json_schema
    return model, schema


def _get_tool_strict_schema(func: Callable[..., Any]) -> dict[str, Any]:
    entry = _get_tool_cache_entry(func)
    if entry is not None and entry.strict_json_schema is not None:
        return entry.strict_json_schema

    model = _get_or_build_tool_model(func, entry)
    schema = _strict.to_strict_json_schema(model, null_sentinel_for_defaults=True)
    if entry is not None:
        with _SCHEMA_CACHE_LOCK:
            if entry.strict_json_schema is None:
                entry.strict_json_schema = schema
            return entry.strict_json_schema
    return schema


def build_legacy_openai_schema(
    function_tool: FunctionTool, *, internally_tagged: bool = False
) -> dict[str, Any]:
    """non-strict mode tool description
    see https://serde.rs/enum-representations.html for the internally tagged representation"""
    _, cached_schema = _get_tool_model_and_schema(function_tool)
    schema = _copy_schema(cached_schema)
    info = function_tool.info

    if internally_tagged:
        return {
            "name": info.name,
            "description": info.description or "",
            "parameters": schema,
            "type": "function",
        }
    else:
        return {
            "type": "function",
            "function": {
                "name": info.name,
                "description": info.description or "",
                "parameters": schema,
            },
        }


def build_strict_openai_schema(
    function_tool: FunctionTool,
) -> dict[str, Any]:
    """strict mode tool description"""
    schema = _copy_schema(_get_tool_strict_schema(function_tool))
    info = function_tool.info

    return {
        "type": "function",
        "function": {
            "name": info.name,
            "strict": True,
            "description": info.description or "",
            "parameters": schema,
        },
    }


ResponseFormatT = TypeVar("ResponseFormatT", default=None)


def is_typed_dict(cls: type | Any) -> bool:
    return isinstance(cls, type) and issubclass(cls, dict) and hasattr(cls, "__annotations__")


# mostly from https://github.com/openai/openai-python/blob/main/src/openai/lib/_parsing/_completions.py
# and https://github.com/instructor-ai/instructor/blob/be7821e34fb10f7dabf658d684135297a2e40ef3/instructor/process_response.py#L812C1-L816C10


def to_response_format_param(
    response_format: type | dict[str, Any],
) -> tuple[str, type[BaseModel] | TypeAdapter[Any]]:
    if isinstance(response_format, dict):
        # TODO(theomonnom): better type validation, copy TypedDict from OpenAI
        if response_format.get("type", "") not in ("text", "json_schema", "json_object"):
            raise TypeError("Unsupported response_format type")

        # TODO(long): fix return value
        raise TypeError("Unsupported response_format type")
        return response_format

    # add support for TypedDict
    if is_typed_dict(response_format):
        response_format = create_model(
            response_format.__name__,
            **{k: (v, ...) for k, v in response_format.__annotations__.items()},  # type: ignore
        )
    json_schema_type: type[BaseModel] | TypeAdapter[Any] | None = None
    if inspect.isclass(response_format) and issubclass(response_format, BaseModel):
        name = response_format.__name__
        json_schema_type = response_format
    elif inspect.isclass(response_format) and hasattr(
        response_format, "__pydantic_config__"
    ):  # @pydantic.dataclass
        name = response_format.__name__
        json_schema_type = TypeAdapter(response_format)
    else:
        raise TypeError(f"Unsupported response_format type - {response_format}")

    return name, json_schema_type


def _response_format_cache_matches(
    entry: _ResponseFormatSchemaEntry, response_format: type[Any]
) -> bool:
    if response_format.__name__ != entry.name:
        return False
    if entry.annotations is not None:
        annotate = getattr(response_format, "__annotate__", None)
        return (id(annotate) if annotate is not None else None) == entry.annotate_id and _safe_eq(
            getattr(response_format, "__annotations__", None), entry.annotations
        )
    core_schema = getattr(response_format, "__pydantic_core_schema__", None)
    validator = getattr(response_format, "__pydantic_validator__", None)
    return (id(core_schema) if core_schema is not None else None) == entry.core_schema_id and (
        id(validator) if validator is not None else None
    ) == entry.validator_id


def to_openai_response_format(response_format: type | dict[str, Any]) -> dict[str, Any]:
    if isinstance(response_format, dict):
        return response_format

    if inspect.isclass(response_format):
        with _SCHEMA_CACHE_LOCK:
            cached = _RESPONSE_FORMAT_SCHEMA_CACHE.get(response_format)
        if cached is not None and _response_format_cache_matches(cached, response_format):
            return {
                "type": "json_schema",
                "json_schema": {
                    "schema": _copy_schema(cached.strict_schema),
                    "name": cached.name,
                    "strict": True,
                },
            }

    name, json_schema_type = to_response_format_param(response_format)

    # No null sentinel here: nothing resolves it on the decode side (users validate
    # the raw payload themselves), so the schema must be exactly what validation
    # accepts. Defaulted fields stay required; the model produces their values.
    schema = _strict.to_strict_json_schema(json_schema_type)

    if inspect.isclass(response_format) and getattr(response_format, "__pydantic_complete__", True):
        if is_typed_dict(response_format):
            ann = dict(response_format.__annotations__)
            if not _references_target(ann, response_format):
                annotate = getattr(response_format, "__annotate__", None)
                entry = _ResponseFormatSchemaEntry(
                    name=name,
                    annotations=ann,
                    annotate_id=id(annotate) if annotate is not None else None,
                    core_schema_id=None,
                    validator_id=None,
                    strict_schema=_copy_schema(schema),
                )
                with _SCHEMA_CACHE_LOCK:
                    _RESPONSE_FORMAT_SCHEMA_CACHE[response_format] = entry
        else:
            core_schema = getattr(response_format, "__pydantic_core_schema__", None)
            validator = getattr(response_format, "__pydantic_validator__", None)
            entry = _ResponseFormatSchemaEntry(
                name=name,
                annotations=None,
                annotate_id=None,
                core_schema_id=id(core_schema) if core_schema is not None else None,
                validator_id=id(validator) if validator is not None else None,
                strict_schema=_copy_schema(schema),
            )
            with _SCHEMA_CACHE_LOCK:
                _RESPONSE_FORMAT_SCHEMA_CACHE[response_format] = entry

    return {
        "type": "json_schema",
        "json_schema": {
            "schema": schema,
            "name": name,
            "strict": True,
        },
    }


def _inject_schema_defaults(value: Any, *, schema: dict[str, Any], root: dict[str, Any]) -> Any:
    ref = schema.get("$ref")
    if isinstance(ref, str):
        resolved = _strict.resolve_ref(root=root, ref=ref)
        if isinstance(resolved, dict):
            schema = {**resolved, **schema}

    if value is None:
        if "default" in schema and not _json_schema_allows_null(schema, root=root):
            return copy.deepcopy(schema["default"])
        return None

    all_of = schema.get("allOf")
    if isinstance(all_of, list):
        for variant in all_of:
            if isinstance(variant, dict):
                value = _inject_schema_defaults(value, schema=variant, root=root)

    for union_key in ("anyOf", "oneOf"):
        variants = schema.get(union_key)
        if isinstance(variants, list):
            for variant in variants:
                if isinstance(variant, dict) and _json_schema_matches(value, variant, root=root):
                    return _inject_schema_defaults(value, schema=variant, root=root)

    if isinstance(value, dict):
        properties = schema.get("properties")
        additional = schema.get("additionalProperties")
        if isinstance(properties, dict) or isinstance(additional, dict):
            # additionalProperties only governs keys not declared in properties
            def _inject_entry(key: str, item: Any) -> Any:
                prop = properties.get(key) if isinstance(properties, dict) else None
                if isinstance(prop, dict):
                    return _inject_schema_defaults(item, schema=prop, root=root)
                if isinstance(additional, dict):
                    return _inject_schema_defaults(item, schema=additional, root=root)
                return item

            return {key: _inject_entry(key, item) for key, item in value.items()}

    if isinstance(value, list):
        prefix_items = schema.get("prefixItems")
        items = schema.get("items")
        if isinstance(prefix_items, list) or isinstance(items, dict):
            # prefixItems covers positional slots (fixed tuples); items the rest
            def _inject_item(i: int, item: Any) -> Any:
                if (
                    isinstance(prefix_items, list)
                    and i < len(prefix_items)
                    and isinstance(prefix_items[i], dict)
                ):
                    return _inject_schema_defaults(item, schema=prefix_items[i], root=root)
                if isinstance(items, dict):
                    return _inject_schema_defaults(item, schema=items, root=root)
                return item

            return [_inject_item(i, item) for i, item in enumerate(value)]

    return value


def _json_schema_allows_null(
    schema: dict[str, Any], *, root: dict[str, Any], seen_refs: set[str] | None = None
) -> bool:
    """Whether ``null`` is a valid instance of ``schema``.

    JSON schema keywords are conjunctive: null must satisfy every constraint
    present (type, enum, const, allOf, unions, $ref), so any keyword that
    rejects null makes the whole schema reject it.
    """
    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref in (seen_refs or set()):
            return False
        resolved = _strict.resolve_ref(root=root, ref=ref)
        if isinstance(resolved, dict) and not _json_schema_allows_null(
            resolved, root=root, seen_refs={*(seen_refs or set()), ref}
        ):
            return False

    typ = schema.get("type")
    if isinstance(typ, str) and typ != "null":
        return False
    if isinstance(typ, list) and "null" not in typ:
        return False

    if "const" in schema and schema["const"] is not None:
        return False
    enum = schema.get("enum")
    if isinstance(enum, list) and None not in enum:
        return False

    all_of = schema.get("allOf")
    if isinstance(all_of, list) and not all(
        _json_schema_allows_null(variant, root=root, seen_refs=seen_refs)
        for variant in all_of
        if isinstance(variant, dict)
    ):
        return False

    for union_key in ("anyOf", "oneOf"):
        variants = schema.get(union_key)
        if isinstance(variants, list) and not any(
            isinstance(variant, dict)
            and _json_schema_allows_null(variant, root=root, seen_refs=seen_refs)
            for variant in variants
        ):
            return False

    return True


def _json_schema_matches(value: Any, schema: dict[str, Any], *, root: dict[str, Any]) -> bool:
    ref = schema.get("$ref")
    if isinstance(ref, str):
        resolved = _strict.resolve_ref(root=root, ref=ref)
        if isinstance(resolved, dict):
            schema = {**resolved, **schema}

    if value is None and "default" in schema and not _json_schema_allows_null(schema, root=root):
        return True

    if "const" in schema and value != schema["const"]:
        return False
    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        return False

    typ = schema.get("type")
    if isinstance(typ, list):
        return any(_json_type_matches(value, item) for item in typ if isinstance(item, str))
    if isinstance(typ, str) and not _json_type_matches(value, typ):
        return False

    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list) and not all(key in value for key in required):
            return False
        properties = schema.get("properties")
        if isinstance(properties, dict):
            # the strict wire schema closes objects (additionalProperties: false),
            # so a key outside the declared properties rules this variant out;
            # otherwise a payload meant for a sibling union variant matches any
            # variant that merely ignores the extra keys
            if schema.get("additionalProperties") in (None, False) and any(
                key not in properties for key in value
            ):
                return False
            for key, item in value.items():
                property_schema = properties.get(key)
                if isinstance(property_schema, dict) and not _json_schema_matches(
                    item, property_schema, root=root
                ):
                    return False

    return True


def _json_type_matches(value: Any, typ: str) -> bool:
    if typ == "null":
        return value is None
    if typ == "object":
        return isinstance(value, dict)
    if typ == "array":
        return isinstance(value, list)
    if typ == "boolean":
        return isinstance(value, bool)
    if typ == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if typ == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if typ == "string":
        return isinstance(value, str)
    return True


def function_arguments_to_pydantic_model(func: Callable[..., Any]) -> type[BaseModel]:
    """Create a Pydantic model from a function's signature. (excluding context types)"""
    return _get_or_build_tool_model(func, _get_tool_cache_entry(func))


# Patterns for chat-template tokens that sometimes leak into tool-call arguments
# when the model fumbles its own special-token formatting. Ordered: well-formed
# delimiters first (so we don't leave dangling halves), then stragglers.
# Covers Qwen/ChatML-style (`<|im_start|>`, `<|tool_call|>`, the leaked `<|"|"`
# we've seen from Gemma 4) and Gemma turn markers (`<start_of_turn>` /
# `<end_of_turn>`).
_TEMPLATE_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<\|[^<>|]{0,40}\|>"),  # well-formed <|...|>
    re.compile(r"<\|[^<>a-zA-Z0-9_]{0,10}"),  # dangling start <|"|" etc.
    re.compile(r"[^<>a-zA-Z0-9_]{0,10}\|>"),  # dangling end
    re.compile(r"<(?:start|end)_of_turn>"),  # Gemma turn markers
)


def _strip_template_tokens(value: Any) -> Any:
    """Recursively remove leaked chat-template tokens from string values.

    Only applied after a JSON repair pass — we don't want to silently rewrite
    legitimate arguments that happen to contain `<|...|>` substrings.
    """
    if isinstance(value, str):
        out = value
        for pat in _TEMPLATE_TOKEN_PATTERNS:
            out = pat.sub("", out)
        return out.strip()
    if isinstance(value, list):
        cleaned = [_strip_template_tokens(v) for v in value]
        # Drop empties that were left behind purely as separators between leaked
        # tokens (e.g. `["<|", "X<|", ""]` -> `["X"]`).
        return [v for v in cleaned if v not in ("", None)]
    if isinstance(value, dict):
        return {k: _strip_template_tokens(v) for k, v in value.items()}
    return value


def parse_function_arguments(json_arguments: str) -> dict[str, Any]:
    """Parse a raw JSON tool-call arguments string into a dict.

    First tries strict parsing; if the JSON is malformed (common with smaller /
    open-weight models that fumble special tokens or escaping), falls back to
    ``json_repair`` and then strips known chat-template token leaks.

    Raises ``ValueError`` if the arguments can't be recovered or don't decode
    to a dict-shaped value.
    """
    try:
        args_dict: Any = from_json(json_arguments)
    except ValueError as strict_err:
        repaired = json_repair.loads(json_arguments)
        if repaired == "":
            # json_repair returns "" when it can't recover anything meaningful.
            raise ValueError(
                f"could not parse function arguments as JSON: {strict_err}: {json_arguments[:200]}"
            ) from strict_err
        # After a repair, also strip leaked chat-template tokens — many of
        # the failures we see are caused by `<|...|>` markers bleeding into
        # the model's structured output.
        cleaned = _strip_template_tokens(repaired)
        logger.warning(
            "repaired malformed function-call JSON arguments",
            extra={
                "lk.pii.raw_arguments": json_arguments[:500],
                "lk.pii.repaired": cleaned,
                ATTR_LK_ERROR: str(strict_err),
            },
        )
        args_dict = cleaned

    # Some providers (e.g. Nova Sonic) double-encode tool arguments as nested
    # JSON strings. Unwrap until we reach a non-string value.
    while isinstance(args_dict, str):
        try:
            args_dict = from_json(args_dict)
        except Exception:
            raise ValueError(
                f"function arguments decoded to a non-JSON string: {args_dict[:200]}"
            ) from None

    if args_dict is None:
        return {}
    if not isinstance(args_dict, dict):
        raise ValueError(
            f"expected dict from function arguments, "
            f"got {type(args_dict).__name__}: {json_arguments[:200]}"
        )
    return args_dict


def _repaired_arguments_json(json_arguments: str, args_dict: dict[str, Any]) -> str | None:
    """Return valid JSON for ``args_dict`` when parsing ``json_arguments`` needed a repair.

    Valid arguments return None, so history keeps them exactly as the model wrote them.
    """
    try:
        if from_json(json_arguments) == args_dict:
            return None
    except ValueError:
        pass
    return json.dumps(args_dict, default=str)


def prepare_function_arguments(
    *,
    fnc: FunctionTool | RawFunctionTool,
    json_arguments: str | dict[str, Any],
    call_ctx: RunContext[Any] | None = None,
    fnc_call: FunctionCall | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:  # returns args, kwargs
    """Create the positional and keyword arguments to call a function tool from
    the raw function output from the LLM.

    Argument-validation failures (bad JSON, pydantic ValidationError, missing
    required params) are surfaced as :class:`ToolError` so the LLM gets a
    concrete error message and can self-correct on its next turn.

    When ``fnc_call`` is provided and ``json_arguments`` is a string, the
    canonicalized JSON (post json_repair) is written back to
    ``fnc_call.arguments`` BEFORE validation runs.
    """
    # phase 1: parse — raw JSON failures raise ToolError immediately (no
    # canonical to provide since the input itself was unparseable)
    if isinstance(json_arguments, dict):
        args_dict = json_arguments
    else:
        try:
            args_dict = parse_function_arguments(json_arguments)
        except ValueError as e:
            logger.error(
                "failed to parse tool arguments",
                extra={"function": fnc.info.name, "lk.pii.arguments": json_arguments},
            )
            raise ToolError(f"Error parsing arguments for `{fnc.info.name}`: {e}") from e

        # write canonical BEFORE validation so a downstream validation failure
        # still leaves valid JSON in chat history
        if fnc_call is not None and (
            repaired := _repaired_arguments_json(json_arguments, args_dict)
        ):
            fnc_call.arguments = repaired

    # phase 2: validate + bind
    try:
        return _prepare_function_arguments(fnc=fnc, args_dict=args_dict, call_ctx=call_ctx)
    except ToolError:
        raise
    except (pydantic.ValidationError, ValueError, TypeError) as e:
        logger.error(
            "failed to parse tool arguments",
            extra={"function": fnc.info.name, "lk.pii.arguments": json_arguments},
        )
        raise ToolError(f"Error parsing arguments for `{fnc.info.name}`: {e}") from e
    except Exception:
        logger.exception(
            "failed to parse tool arguments",
            extra={"function": fnc.info.name, "lk.pii.arguments": json_arguments},
        )
        raise


def _validate_function_arguments(
    fnc: FunctionTool, args_dict: dict[str, Any], entry: _ToolCacheEntry | None
) -> dict[str, Any]:
    model_type, schema = _get_tool_model_and_schema(fnc, entry)

    # Strict LLM schemas represent defaulted fields as nullable (see
    # _ensure_strict_json_schema): null means "use the default". Resolve
    # the sentinel, including in nested models, before validation.
    args_dict = _inject_schema_defaults(args_dict, schema=schema, root=schema)

    model = model_type.model_validate(args_dict)  # can raise ValidationError
    return _shallow_model_dump(model)


def validated_arguments(
    fnc: FunctionTool | RawFunctionTool, args_dict: dict[str, Any]
) -> dict[str, Any]:
    """A tool call's arguments after schema validation, keyed by parameter name.

    Every declared parameter is present — an omitted one carries its default — and
    values are coerced to their annotated types, so ``{"order_id": "5"}`` and
    ``{"order_id": "5", "locale": None}`` produce the same mapping, as do ``1`` and
    ``1.0`` for a ``float`` parameter. That makes this the form to compare two calls
    on (see ``DuplicateScope``), not the raw arguments the LLM emitted.

    Raises the same validation errors as calling the tool would. Raw function tools
    have no per-parameter schema, so their arguments are returned exactly as sent.
    """
    if isinstance(fnc, RawFunctionTool):
        return args_dict

    return _validate_function_arguments(fnc, args_dict, _get_tool_cache_entry(fnc))


def _prepare_function_arguments(
    *,
    fnc: FunctionTool | RawFunctionTool,
    args_dict: dict[str, Any],
    call_ctx: RunContext[Any] | None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if isinstance(fnc, FunctionTool):
        entry = _get_tool_cache_entry(fnc)
        raw_fields = _validate_function_arguments(fnc, args_dict, entry)
        signature, context_params = _get_tool_signature_and_context(fnc, entry)
    elif isinstance(fnc, RawFunctionTool):
        signature, context_params = _get_tool_signature_and_context(fnc)
        # e.g async def open_gate(self, raw_arguments: dict[str, object]):
        # raw_arguments is required when using raw function tools
        raw_fields = {
            "raw_arguments": args_dict,
        }
    else:
        raise ValueError(f"Unsupported function tool type: {type(fnc)}")

    # inject RunContext (or subclasses) if needed
    context_dict: dict[str, Any] = {}
    if call_ctx is not None:
        for param_name, expected_type in context_params:
            if isinstance(call_ctx, expected_type):
                context_dict[param_name] = call_ctx
            else:
                logger.error(
                    "tool context parameter type did not match",
                    extra={
                        "parameter": param_name,
                        "expected_type": expected_type.__name__,
                        "actual_type": type(call_ctx).__name__,
                    },
                )

    bound = signature.bind(**{**raw_fields, **context_dict})
    bound.apply_defaults()
    return bound.args, bound.kwargs


def _shallow_model_dump(model: BaseModel, *, by_alias: bool = False) -> dict[str, Any]:
    result = {}
    for name, field_info in model.__class__.model_fields.items():
        key = field_info.alias if by_alias and field_info.alias else name
        result[key] = getattr(model, name)
    return result


@dataclass
class ThinkingTokenFilter:
    """State for stripping thinking tokens from streamed content."""

    start_tag: str = THINK_TAG_START
    end_tag: str = THINK_TAG_END
    _buffer: str = ""
    _end_marker: str | None = None


def _partial_marker_length(content: str, markers: tuple[str, ...]) -> int:
    return max(
        (
            length
            for marker in markers
            for length in range(1, min(len(content), len(marker) - 1) + 1)
            if content.endswith(marker[:length])
        ),
        default=0,
    )


def _flatten_delta_content(content: Any) -> str | None:
    """Flatten list-shaped streaming delta content to its concatenated text.

    The OpenAI-compatible ecosystem allows ``delta.content`` to be a list of
    typed content parts (``[{"type": "text", "text": ...}]``) instead of a
    plain string — Mistral emits this shape on some streamed chunks — and the
    openai SDK constructs stream models without validation, so the list
    reaches us as-is when the plugin points at such a provider (#6323).
    """
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
                continue
            text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
            if isinstance(text, str):
                parts.append(text)
        # no text part at all carries no content, unlike a part that carries an
        # empty string - that one is kept, like a plain "" delta
        return "".join(parts) if parts else None
    logger.debug(
        "ignored a streaming delta with an unsupported content type",
        extra={"content_type": type(content).__name__},
    )
    return None


def strip_thinking_tokens(
    content: str | list[Any] | None, state: ThinkingTokenFilter, *, final: bool = False
) -> str | None:
    content = _flatten_delta_content(content)
    if content is not None:
        state._buffer += content

    visible: list[str] = []
    while state._buffer:
        if state._end_marker is not None:
            idx = state._buffer.find(state._end_marker)
            if idx < 0:
                keep = _partial_marker_length(state._buffer, (state._end_marker,))
                state._buffer = state._buffer[-keep:] if keep else ""
                break

            state._buffer = state._buffer[idx + len(state._end_marker) :]
            state._end_marker = None
            continue

        idx = state._buffer.find(state.start_tag)
        if idx >= 0:
            visible.append(state._buffer[:idx])
            state._buffer = state._buffer[idx + len(state.start_tag) :]
            state._end_marker = state.end_tag
            continue

        keep = _partial_marker_length(state._buffer, (state.start_tag,))
        visible.append(state._buffer[:-keep] if keep else state._buffer)
        state._buffer = state._buffer[-keep:] if keep else ""
        break

    if final:
        if state._end_marker is None:
            visible.append(state._buffer)
        state._buffer = ""
        state._end_marker = None

    result = "".join(visible)
    return result or ("" if content == "" else None)


def _is_valid_function_output(value: Any) -> bool:
    VALID_TYPES = (str, int, float, bool, complex, type(None))

    if isinstance(value, VALID_TYPES):
        return True
    elif (
        isinstance(value, list)
        or isinstance(value, set)
        or isinstance(value, frozenset)
        or isinstance(value, tuple)
    ):
        return all(_is_valid_function_output(item) for item in value)
    elif isinstance(value, dict):
        return all(
            isinstance(key, VALID_TYPES) and _is_valid_function_output(val)
            for key, val in value.items()
        )
    return False


@dataclass
class FunctionCallResult:
    fnc_call: FunctionCall
    fnc_call_out: FunctionCallOutput
    raw_output: Any
    raw_exception: BaseException | None
    fnc_call_updates: list[tuple[FunctionCall, FunctionCallOutput]] = field(default_factory=list)
    """Synthesized pairs from any ``ctx.update()`` calls during this standalone
    execution. Empty unless the tool actually called ``ctx.update()``."""


def make_function_call_output(
    *,
    fnc_call: FunctionCall,
    output: Any,
    exception: BaseException | None,
) -> FunctionCallResult:
    """Create a FunctionCallResult, handling ToolError, StopResponse, and validation."""
    from .chat_context import FunctionCallOutput
    from .tool_context import StopResponse, ToolError, ToolResult

    if isinstance(output, BaseException):
        exception = output
        output = None

    if isinstance(exception, ToolError):
        return FunctionCallResult(
            fnc_call=fnc_call,
            fnc_call_out=FunctionCallOutput(
                name=fnc_call.name,
                call_id=fnc_call.call_id,
                output=exception.message,
                is_error=True,
            ),
            raw_output=output,
            raw_exception=exception,
        )

    if isinstance(exception, StopResponse):
        # StopResponse asks for silence, not for the call to go unanswered
        return FunctionCallResult(
            fnc_call=fnc_call,
            fnc_call_out=FunctionCallOutput(
                name=fnc_call.name,
                call_id=fnc_call.call_id,
                output="",
                is_error=False,
                reply_required=False,
            ),
            raw_output=output,
            raw_exception=exception,
        )

    if exception is not None:
        return FunctionCallResult(
            fnc_call=fnc_call,
            fnc_call_out=FunctionCallOutput(
                name=fnc_call.name,
                call_id=fnc_call.call_id,
                output="An internal error occurred",
                is_error=True,
            ),
            raw_output=output,
            raw_exception=exception,
        )

    raw_output = output
    reply_required = True
    if isinstance(output, ToolResult):
        reply_required = output.reply_required
        output = output.output

    if not _is_valid_function_output(output):
        logger.error(
            "tool returned an invalid output",
            extra={"call_id": fnc_call.call_id, "lk.pii.output": output, "function": fnc_call.name},
        )
        return FunctionCallResult(
            fnc_call=fnc_call,
            fnc_call_out=FunctionCallOutput(
                name=fnc_call.name,
                call_id=fnc_call.call_id,
                output="the tool returned an invalid output",
                is_error=True,
                reply_required=reply_required,
            ),
            raw_output=raw_output,
            raw_exception=None,
        )

    return FunctionCallResult(
        fnc_call=fnc_call,
        fnc_call_out=FunctionCallOutput(
            name=fnc_call.name,
            call_id=fnc_call.call_id,
            output="" if output is None else str(output),
            is_error=False,
            reply_required=reply_required,
        ),
        raw_output=raw_output,
        raw_exception=None,
    )


async def execute_function_call(
    tool_call: FunctionToolCall,
    tool_ctx: ToolContext,
    *,
    call_ctx: RunContext[Any] | None = None,
) -> FunctionCallResult:
    """Execute a function tool call and return the result."""
    from .chat_context import FunctionCall, FunctionCallOutput

    fnc_call = FunctionCall(
        call_id=tool_call.call_id,
        name=tool_call.name,
        arguments=tool_call.arguments or "{}",
        extra=tool_call.extra or {},
    )

    function_tool = tool_ctx.function_tools.get(tool_call.name)
    if function_tool is None:
        logger.warning("ignoring call to an unknown tool", extra={"function": tool_call.name})
        # Name the available tools so the model can self-correct
        msg = (
            f"Unknown function: {tool_call.name} - available tools: "
            f"{', '.join(tool_ctx.function_tools.keys())}"
        )
        return FunctionCallResult(
            fnc_call=fnc_call,
            fnc_call_out=FunctionCallOutput(
                name=tool_call.name,
                call_id=tool_call.call_id,
                output=msg,
                is_error=True,
            ),
            raw_output=None,
            raw_exception=ValueError(msg),
        )

    try:
        raw_args = tool_call.arguments or "{}"
        fnc_args, fnc_kwargs = prepare_function_arguments(
            fnc=function_tool,
            json_arguments=raw_args,
            call_ctx=call_ctx,
            fnc_call=fnc_call,
        )
        result = function_tool(*fnc_args, **fnc_kwargs)
        if asyncio.iscoroutine(result):
            result = await result

        out = make_function_call_output(fnc_call=fnc_call, output=result, exception=None)

    except Exception as e:
        if not isinstance(e, ToolError):
            logger.exception(
                "tool execution failed",
                extra={
                    "call_id": tool_call.call_id,
                    "lk.pii.arguments": tool_call.arguments,
                    "function": tool_call.name,
                },
            )
        out = make_function_call_output(fnc_call=fnc_call, output=None, exception=e)

    # surface any ctx.update() calls so callers can inspect them
    if call_ctx is not None and call_ctx._updates:
        out.fnc_call_updates = list(call_ctx._updates)
    return out
