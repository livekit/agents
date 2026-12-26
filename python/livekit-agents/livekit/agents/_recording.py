from __future__ import annotations

from typing import overload

from ._generated.recording_options import RecordingOptions
from ._generated.telemetry import RecordingRequest
from .types import NotGiven


@overload
def recording_request(record: bool | RecordingOptions) -> RecordingRequest: ...


@overload
def recording_request(record: None) -> None: ...


@overload
def recording_request(record: NotGiven) -> NotGiven: ...


def recording_request(
    record: bool | RecordingOptions | None | NotGiven,
) -> RecordingRequest | None | NotGiven:
    if isinstance(record, NotGiven):
        return record
    if record is None:
        return None
    if isinstance(record, bool):
        return RecordingRequest(audio=record, traces=record, logs=record, transcript=record)
    return RecordingRequest(**record)
