from __future__ import annotations

import logging

import pytest
from google.cloud.texttospeech import SsmlVoiceGender

from livekit.plugins.google.tts import TTS

pytestmark = pytest.mark.plugin("google")


def test_auto_selected_voice_clone_model_logs_without_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    key = "test-voice-clone-key"
    with caplog.at_level(logging.DEBUG, logger="livekit.plugins.google"):
        tts = TTS(voice_cloning_key=key, credentials_info={"type": "service_account"})

    assert tts._opts.voice.voice_clone.voice_cloning_key == key
    [record] = [r for r in caplog.records if r.getMessage() == "selected a Google TTS voice model"]
    assert record.__dict__["model"] == "chirp_3"
    assert all(key not in repr(r.__dict__) for r in caplog.records)


def test_gender_is_unspecified_when_not_given() -> None:
    """Every Google voice has a fixed gender; NEUTRAL is rejected for Neural2 voices (#7951)."""
    tts = TTS(
        voice_name="en-IN-Neural2-B",
        language="en-IN",
        credentials_info={"type": "service_account"},
    )
    assert tts._opts.voice.ssml_gender == SsmlVoiceGender.SSML_VOICE_GENDER_UNSPECIFIED


@pytest.mark.parametrize(
    "gender, expected",
    [
        ("male", SsmlVoiceGender.MALE),
        ("female", SsmlVoiceGender.FEMALE),
        ("neutral", SsmlVoiceGender.NEUTRAL),
    ],
)
def test_explicit_gender_is_kept(gender: str, expected: SsmlVoiceGender) -> None:
    tts = TTS(gender=gender, credentials_info={"type": "service_account"})
    assert tts._opts.voice.ssml_gender == expected
