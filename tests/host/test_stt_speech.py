"""The speech a stream's reports make: a provider's end held for the final of its words."""

from __future__ import annotations

import asyncio

from livekit.agents import APIConnectOptions, LanguageCode, _core, stt
from tests.fakes import until

SOS, EOS = stt.SpeechEventType.START_OF_SPEECH, stt.SpeechEventType.END_OF_SPEECH
INTERIM, FINAL = stt.SpeechEventType.INTERIM_TRANSCRIPT, stt.SpeechEventType.FINAL_TRANSCRIPT
EN = LanguageCode("en")


class _Provider(stt.STT):
    def __init__(self) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=True, interim_results=True))
        self.reports: asyncio.Queue[stt.Report] = asyncio.Queue()

    async def _recognize_impl(self, buffer: object, **_: object) -> stt.SpeechEvent:
        raise NotImplementedError

    def stream(self, **_: object) -> stt.RecognizeStream:
        return _Stream(stt=self, conn_options=APIConnectOptions(max_retry=0))


class _Stream(stt.RecognizeStream):
    provider_vad = True

    async def _run(self) -> None:
        assert isinstance(self._stt, _Provider)
        while True:
            self.report(await self._stt.reports.get())


# Catches: a provider's end that came before the final of the words it heard closing the turn
# without them, or a pause, however long, cutting the speech before that final.
async def test_an_end_before_the_final_waits_for_it_however_long() -> None:
    provider = _Provider()
    stream = provider.stream()
    events: list[stt.SpeechEvent] = []
    reader = asyncio.create_task(_collect(stream, events))
    try:
        heard: list[stt.Report] = [
            stt.SpeechStarted(speech_start_time=12.5),
            stt.Transcript("book a flight to Par", EN, request_id="r1"),
            stt.SpeechEnded(),
        ]
        for report in heard:
            provider.reports.put_nowait(report)
        await until(lambda: len(events) == 3, "the interim and pending end")
        # a timer releasing the end would make the interim final before the provider's final
        _core.skip_host_time(5.0)
        assert stream.speaking, "the end waits for the final"
        provider.reports.put_nowait(
            stt.Transcript("book a flight to Paris", EN, final=True, request_id="r1")
        )
        await until(lambda: len(events) == 5, "the final and the end")
    finally:
        await stream.aclose()
        await reader

    assert [(e.type, e.alternatives[0].text if e.alternatives else "") for e in events] == [
        (SOS, ""),
        (INTERIM, "book a flight to Par"),
        (stt.SpeechEventType.END_OF_SPEECH_PENDING, ""),
        (FINAL, "book a flight to Paris"),
        (EOS, ""),
    ]
    assert events[0].speech_start_time == 12.5
    assert {e.utterance for e in events} == {1}, "the late final is the same utterance's"
    assert events[3].request_id == events[4].request_id == "r1"


# Catches: a transcript its provider gave no time for placed at the stream's opening, long before
# its words, which ends the turn at once.
async def test_a_transcript_without_a_time_is_not_placed_at_the_streams_start() -> None:
    provider = _Provider()
    stream = provider.stream()
    stream.start_time_offset = offset = 10.0
    events: list[stt.SpeechEvent] = []
    reader = asyncio.create_task(_collect(stream, events))
    try:
        for start, end in [(offset, offset), (offset + 1.0, offset + 2.0), (offset + 3.0, 0.0)]:
            provider.reports.put_nowait(
                stt.Transcript("hello", EN, final=True, start_time=start, end_time=end)
            )
        await until(lambda: [e.type for e in events].count(FINAL) == 3, "the finals")
    finally:
        await stream.aclose()
        await reader
    finals = [e.alternatives[0] for e in events if e.type == FINAL]
    assert [(f.start_time, f.end_time) for f in finals] == [
        (0.0, 0.0),
        (11.0, 12.0),
        (13.0, 0.0),
    ]


async def _collect(stream: stt.RecognizeStream, events: list[stt.SpeechEvent]) -> None:
    async for event in stream:
        events.append(event)
