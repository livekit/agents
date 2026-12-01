"""Smoke tests for livekit-plugins-saidwire. No network, no API key."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from livekit.plugins import saidwire

pytestmark = pytest.mark.unit

KEY = "sk_test_fake.secretsecretsecret"


def _w(word: str, start: float, end: float) -> dict:
    return {"word": word, "start": start, "end": end}


def test_capabilities_and_validation(monkeypatch):
    monkeypatch.delenv("SAIDWIRE_API_KEY", raising=False)
    with pytest.raises(ValueError):
        saidwire.STT()
    with pytest.raises(ValueError):
        saidwire.STT(api_key=KEY, language="de")
    monkeypatch.setenv("SAIDWIRE_API_KEY", KEY)
    s = saidwire.STT()
    c = s.capabilities
    assert c.streaming and c.interim_results and c.manual_flush and c.offline_recognize
    assert c.aligned_transcript == "word"
    assert s.provider == "Saidwire" and s.model == "saidwire-en-2026-10-30"
    assert saidwire.STT(base_url="https://api.saidwire.com/v1/listen")._opts.base_url == (
        "wss://api.saidwire.com/v1/listen"
    )


def test_update_options_updates_interim_capability():
    s = saidwire.STT(api_key=KEY)
    s.update_options(interim_results=False)
    assert s.capabilities.interim_results is False
    s.update_options(interim_results=True)
    assert s.capabilities.interim_results is True


def test_dedupe_drops_audio_already_delivered():
    words = [_w("shops", 0.95, 1.1), _w("near", 1.2, 1.4)]
    kept, end, last = saidwire.stt._dedupe_words(words, 1.1, "shops")
    assert [x["word"] for x in kept] == ["near"] and end == 1.4 and last == "near"
    kept, _, _ = saidwire.stt._dedupe_words(words, 0.0, "")
    assert kept == words


def test_dedupe_drops_word_recut_by_finalize():
    # a Finalize cut "shop"; its answer decodes the same word again as "shops"
    shops = _w("shops", 0.3, 0.6)
    kept, _, _ = saidwire.stt._dedupe_words([shops], 0.4, "shop", cut_repeat=True)
    assert kept == []


def test_dedupe_keeps_repeated_speech():
    # outside a Finalize answer a repeat is real speech: "no." then "no, wait"
    no2 = _w("no", 0.35, 0.6)
    kept, _, _ = saidwire.stt._dedupe_words([no2, _w("wait", 0.7, 0.9)], 0.4, "no")
    assert [x["word"] for x in kept] == ["no", "wait"]
    # a word starting after the last one ended is new speech even when it shares a prefix
    good = _w("good", 0.5, 0.8)
    kept, _, _ = saidwire.stt._dedupe_words([good], 0.4, "go", cut_repeat=True)
    assert kept == [good]


def _final(words: list[tuple[str, float, float]], *, from_finalize: bool = False) -> dict:
    return {
        "is_final": True,
        "from_finalize": from_finalize,
        "channel": {"alternatives": [{"words": [_w(*x) for x in words]}]},
    }


def _kept(state: SimpleNamespace, msg: dict) -> list[str]:
    out = saidwire.stt.SpeechStream._dedupe(state, msg, persist=True)  # type: ignore[arg-type]
    return [w["word"] for w in out["channel"]["alternatives"][0]["words"]]


def test_dedupe_cut_window_across_finals():
    s = SimpleNamespace(_last_final_end=0.0, _last_final_word="", _after_cut=False)
    # Finalize answer, then the server re-decodes the cut word in the next finals
    assert _kept(s, _final([("coffee", 0.2, 0.6), ("shops", 0.65, 1.0)], from_finalize=True)) == [
        "coffee",
        "shops",
    ]
    assert _kept(s, _final([("shop", 0.9, 1.05)])) == []
    assert _kept(s, _final([("shops", 0.95, 1.1), ("near", 1.2, 1.4)])) == ["near"]
    # the window closed once "near" came through: an ordinary repeat is kept
    assert _kept(s, _final([("near", 1.35, 1.6)])) == ["near"]


def test_stereo_frames_are_sent_as_mono():
    import numpy as np

    from livekit import rtc
    from livekit.plugins.saidwire.stt import _mono_bytes

    left_right = np.array([[100, 300], [-200, 200], [32767, 32767]], dtype=np.int16)
    stereo = rtc.AudioFrame(
        data=left_right.tobytes(), sample_rate=16000, num_channels=2, samples_per_channel=3
    )
    assert np.frombuffer(_mono_bytes(stereo), dtype=np.int16).tolist() == [200, 0, 32767]
    mono = rtc.AudioFrame(
        data=left_right[:, 0].tobytes(), sample_rate=16000, num_channels=1, samples_per_channel=3
    )
    assert _mono_bytes(mono) == left_right[:, 0].tobytes()
