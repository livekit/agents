"""Read-only report of declared provider capabilities."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

Status = Literal["supported", "unsupported", "unknown"]
_FIELDS = {
    "stt": ("streaming", "interim_results", "diarization", "aligned_transcript",
            "manual_flush", "offline_recognize", "keyterms", "chat_context"),
    "tts": ("streaming", "aligned_transcript"),
    "llm": ("streaming", "tool_calls", "structured_output"),
}


def capability_report(
    components: Mapping[str, object],
    *, required: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, object]:
    """Report declared flags without serializing providers, options or secrets.

    Unknown capabilities are not treated as unsupported. The component type
    identifies the pipeline role; provider/model identifiers are omitted to
    avoid inadvertently exposing custom endpoint credentials.
    """
    report = {}
    warnings = []
    for role, fields in _FIELDS.items():
        component = components.get(role)
        try:
            caps = getattr(component, "capabilities", None)
        except Exception:
            caps = None
        flags: dict[str, dict[str, str]] = {}
        requested = set((required or {}).get(role, ()))
        for name in sorted(set(fields) | requested.intersection(fields)):
            try:
                value = getattr(caps, name, None)
            except Exception:
                value = None
            status: Status = "unknown"
            if value is True or (name == "aligned_transcript" and value in ("word", "chunk")):
                status = "supported"
            elif value is False:
                status = "unsupported"
            flags[name] = {"status": status, "provenance": "declared" if status != "unknown"
                           else "unknown"}
            if name in requested and status == "unsupported":
                warnings.append(f"{role}.{name} explicitly unsupported")
        report[role] = flags
    return {"components": report, "warnings": warnings}
