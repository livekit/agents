from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, AsyncIterator, Callable
from typing import Any

import pytest

from livekit import rtc
from livekit.agents import Agent, AgentSession, ModelSettings
from livekit.agents.tts import TTS, StreamAdapter
from livekit.agents.types import USERDATA_TIMED_TRANSCRIPT, FlushSentinel, TimedString
from livekit.agents.voice._agent_text import AgentTextPacer
from livekit.agents.voice.events import ConversationItemAddedEvent
from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities

from .fake_io import FakeAudioInput, FakeAudioOutput
from .fake_llm import FakeLLM, FakeLLMResponse
from .fake_stt import FakeSTT
from .fake_tts import FakeTTS

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

LEAD = 0.7
RATE = 16000


def _frame(duration: float) -> rtc.AudioFrame:
    samples = int(RATE * duration)
    return rtc.AudioFrame(
        data=b"\x00\x00" * samples,
        sample_rate=RATE,
        num_channels=1,
        samples_per_channel=samples,
    )


def _words(*timed: tuple[str, float]) -> list[TimedString]:
    return [TimedString(text, start_time=start, end_time=start + 0.3) for text, start in timed]


class _Harness:
    """A pacer over a fake output, recording (seconds since playback began, text, end)."""

    def __init__(self) -> None:
        self.output = FakeAudioOutput(can_pause=True)
        self.sent: list[tuple[float, str, bool]] = []
        self._loop = asyncio.get_running_loop()
        self._began = self._loop.time()
        self.pacer = AgentTextPacer(audio_output=self.output, send=self._send, lead=LEAD)

    def _send(self, text: str, end_of_segment: bool) -> None:
        self.sent.append((round(self._loop.time() - self._began, 2), text, end_of_segment))

    async def capture(self, duration: float, words: list[TimedString]) -> None:
        self.pacer.push_words(words)
        await self.output.capture_frame(_frame(duration))
        self.pacer.on_captured(duration)

    @property
    def text(self) -> str:
        return "".join(text for _, text, _ in self.sent)


class _RemoteOutput(AudioOutput):
    """An output that says nothing about playback by itself, like an avatar's."""

    def __init__(self) -> None:
        super().__init__(label="remote", capabilities=AudioOutputCapabilities(pause=False))

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)

    def flush(self) -> None:
        super().flush()

    def clear_buffer(self) -> None:
        pass


# -- pacing --


async def test_each_word_is_sent_the_lead_before_it_is_heard() -> None:
    h = _Harness()
    await h.capture(4.0, _words(("There ", 0.0), ("are ", 1.0), ("two.", 2.5)))
    h.output.flush()
    await asyncio.sleep(5)

    assert h.sent == [
        (0.0, "There", False),
        (0.3, " are", False),
        (1.8, " two.", False),
        (4.0, "", True),
    ]


async def test_nothing_is_sent_before_playback_starts() -> None:
    h = _Harness()
    h.output.pause()
    await h.capture(2.0, _words(("There ", 0.0), ("are ", 0.2)))
    await asyncio.sleep(3)
    assert h.sent == []

    h.output.resume()
    assert h.text == "There are"


async def test_words_wait_out_a_pause() -> None:
    h = _Harness()
    await h.capture(4.0, _words(("There ", 0.0), ("are ", 2.0)))
    h.output.flush()
    await asyncio.sleep(1.0)
    h.output.pause()
    await asyncio.sleep(10)
    assert h.text == "There"

    h.output.resume()
    await asyncio.sleep(0.5)
    assert h.sent[1] == (11.3, " are", False)


async def test_an_interruption_sends_only_the_words_that_were_heard() -> None:
    h = _Harness()
    await h.capture(4.0, _words(("There ", 0.0), ("are ", 1.0), ("two ", 2.0), ("nearby.", 3.0)))
    h.output.flush()
    await asyncio.sleep(0.5)
    h.output.clear_buffer()
    await asyncio.sleep(5)

    assert h.text == "There are"
    assert h.sent[-1] == (0.5, "", True)
    assert [end for _, _, end in h.sent].count(True) == 1


async def test_a_reply_interrupted_before_it_plays_sends_nothing() -> None:
    h = _Harness()
    h.output.pause()
    await h.capture(2.0, _words(("There ", 0.0)))
    h.output.clear_buffer()

    assert h.sent == []
    assert h.pacer.sent is False


async def test_words_do_not_run_ahead_of_audio_that_stalled() -> None:
    """The TTS falls behind: playback stands still at the end of the audio it has."""
    h = _Harness()
    await h.capture(1.0, _words(("There ", 0.0)))
    await asyncio.sleep(5)
    await h.capture(2.0, _words(("are ", 2.0)))
    assert h.text == "There"

    await asyncio.sleep(0.29)
    assert h.text == "There"
    await asyncio.sleep(0.05)
    assert h.text == "There are"


async def test_a_playback_report_moves_the_clock() -> None:
    h = _Harness()
    await h.capture(5.0, _words(("There ", 0.0), ("are ", 3.0)))
    await asyncio.sleep(1.0)
    assert h.text == "There"

    h.output.on_playback_progressed(started_at=0.0, offset=0.0, duration=2.5)
    assert h.text == "There are"


async def test_character_timings_are_batched() -> None:
    h = _Harness()
    text = "Maple Cafe and River Roast"
    chars = [
        TimedString(c, start_time=1.0 + i * 0.01, end_time=1.01 + i * 0.01)
        for i, c in enumerate(text)
    ]
    await h.capture(3.0, chars)
    h.output.flush()
    await asyncio.sleep(4)

    assert h.text == text
    assert len(h.sent) <= 8


async def test_expressive_tags_are_not_sent() -> None:
    h = _Harness()
    await h.capture(2.0, _words(("Hello ", 0.0), ('<expr type="expression" ', 0.1)))
    h.pacer.push_words(_words(('label="happy"/>', 0.1), ("there.", 0.2)))
    h.output.flush()
    await asyncio.sleep(3)

    assert h.text == "Hello there."


async def test_words_out_of_order_keep_the_order_they_arrived_in() -> None:
    h = _Harness()
    await h.capture(4.0, _words(("There ", 0.0), ("are ", 2.0), ("two.", 1.0)))
    h.output.flush()
    await asyncio.sleep(5)

    assert h.text == "There are two."


async def test_untimed_text_is_left_for_the_whole_reply() -> None:
    h = _Harness()
    await h.capture(2.0, [TimedString("There "), TimedString("are")])
    h.output.flush()
    await asyncio.sleep(3)

    assert h.sent == []
    assert h.pacer.sent is False


async def test_a_start_time_alone_is_not_a_word_timing() -> None:
    """`tts.StreamAdapter` marks where each sentence starts, and nothing inside it."""
    h = _Harness()
    await h.capture(4.0, [TimedString("Which one would you like?", start_time=0.0)])
    h.output.flush()
    await asyncio.sleep(5)

    assert h.sent == []
    assert h.pacer.sent is False


async def test_a_sentence_long_span_is_not_a_word_timing() -> None:
    h = _Harness()
    sentence = TimedString("Which one would you like?", start_time=0.0, end_time=3.0)
    await h.capture(4.0, [sentence])
    h.output.flush()
    await asyncio.sleep(5)

    assert h.sent == []
    assert h.pacer.sent is False


async def test_words_that_arrive_during_a_pause_wait_for_it_to_end() -> None:
    h = _Harness()
    await h.capture(1.0, _words(("There ", 0.0)))
    await asyncio.sleep(0.9)
    h.output.pause()
    await h.capture(1.0, _words(("are ", 1.2)))
    await asyncio.sleep(5)
    assert h.text == "There"

    h.output.resume()
    assert h.text == "There are"


async def test_words_that_arrive_during_a_pause_are_dropped_by_an_interruption() -> None:
    h = _Harness()
    await h.capture(1.0, _words(("There ", 0.0)))
    await asyncio.sleep(0.9)
    h.output.pause()
    await h.capture(1.0, _words(("are ", 1.2)))
    h.output.clear_buffer()

    assert h.text == "There"
    assert h.sent[-1][2] is True


async def test_a_sentence_between_words_waits_for_the_word_after_it() -> None:
    """Nothing says when the words of a sentence-long span are heard, so it is not sent early."""
    h = _Harness()
    sentence = TimedString("There are two nearby. ", start_time=1.0, end_time=5.0)
    await h.capture(7.0, [*_words(("Sure. ", 0.0)), sentence, *_words(("Which?", 6.0))])
    h.output.flush()
    await asyncio.sleep(5.0)
    assert h.text == "Sure."

    await asyncio.sleep(3.0)
    assert h.sent[1] == (5.3, " There are two nearby. Which?", False)


async def test_a_sentence_at_the_end_is_sent_when_it_has_played() -> None:
    h = _Harness()
    sentence = TimedString("There are two nearby.", start_time=1.0, end_time=5.0)
    await h.capture(5.0, [*_words(("Sure. ", 0.0)), sentence])
    h.output.flush()
    await asyncio.sleep(6.0)

    assert h.sent == [(0.0, "Sure.", False), (5.0, " There are two nearby.", True)]


async def test_an_interrupted_sentence_is_not_sent() -> None:
    h = _Harness()
    sentence = TimedString("There are two nearby.", start_time=1.0, end_time=5.0)
    await h.capture(5.0, [*_words(("Sure. ", 0.0)), sentence])
    h.output.flush()
    await asyncio.sleep(2.0)
    h.output.clear_buffer()

    assert h.sent == [(0.0, "Sure.", False), (2.0, "", True)]


async def test_a_late_start_event_from_the_last_reply_is_ignored() -> None:
    """An avatar reports playback over the network, so its event can outlive the reply."""
    output = _RemoteOutput()
    sent: list[str] = []
    pacer = AgentTextPacer(audio_output=output, send=lambda text, _: sent.append(text), lead=LEAD)
    output.on_playback_started(created_at=0.0)

    pacer.push_words(_words(("There ", 0.0), ("are ", 1.5)))
    await output.capture_frame(_frame(3.0))
    pacer.on_captured(3.0)
    await asyncio.sleep(2.0)
    assert sent == []

    output.on_playback_started(created_at=0.0)
    assert sent == ["There"]
    await asyncio.sleep(0.75)
    assert sent == ["There"]
    await asyncio.sleep(0.1)
    assert sent == ["There", " are"]


async def test_a_second_start_event_puts_the_clock_back() -> None:
    output = _RemoteOutput()
    sent: list[str] = []
    pacer = AgentTextPacer(audio_output=output, send=lambda text, _: sent.append(text), lead=LEAD)
    pacer.push_words(_words(("There ", 0.0), ("are ", 3.0)))
    await output.capture_frame(_frame(5.0))
    pacer.on_captured(5.0)
    output.on_playback_started(created_at=0.0)
    await asyncio.sleep(2.0)

    output.on_playback_started(created_at=0.0)
    await asyncio.sleep(2.0)
    assert sent == ["There"]
    await asyncio.sleep(0.4)
    assert sent == ["There", " are"]


async def test_a_finished_pacer_ignores_the_next_reply() -> None:
    h = _Harness()
    await h.capture(1.0, _words(("One.", 0.0)))
    h.output.flush()
    await asyncio.sleep(2)
    before = list(h.sent)

    await h.output.capture_frame(_frame(1.0))
    h.output.flush()
    await asyncio.sleep(2)
    assert h.sent == before


# -- in a session --


class _PacedSTT(FakeSTT):
    """An STT that takes agent text, recording what the session gives it."""

    def __init__(self, *, lead: float | None = LEAD) -> None:
        super().__init__(fake_user_speeches=[])
        self._capabilities.chat_context = True
        self._lead = lead
        self.words: list[tuple[str, bool]] = []
        self.items: list[tuple[str | None, str | None]] = []

    @property
    def _agent_text_lead(self) -> float | None:
        return self._lead

    def _push_agent_text(self, text: str, *, end_of_segment: bool) -> None:
        self.words.append((text, end_of_segment))

    def _push_conversation_item(self, ev: ConversationItemAddedEvent) -> None:
        if ev.item.type == "message" and ev.item.role == "assistant":
            self.items.append((ev.item.text_content, ev._unsent_agent_text))


class _TimedAgent(Agent):
    """Speaks each reply at one word per half second, with word timings unless told not to."""

    def __init__(self, *, timed: bool = True) -> None:
        super().__init__(instructions="test")
        self._timed = timed

    async def tts_node(
        self, text: AsyncIterable[str], model_settings: ModelSettings
    ) -> AsyncIterator[rtc.AudioFrame]:
        words = "".join([chunk async for chunk in text]).split(" ")
        for i, word in enumerate(words):
            frame = _frame(0.5)
            if self._timed:
                spaced = word if i == len(words) - 1 else f"{word} "
                frame.userdata[USERDATA_TIMED_TRANSCRIPT] = _words((spaced, i * 0.5))
            yield frame


async def _run(
    stt: FakeSTT,
    agent: Agent,
    action: Callable[[AgentSession], Any],
    *,
    speech: TTS | None = None,
    **session_kwargs: Any,
) -> None:
    reply = FakeLLMResponse(input="hi", content="Maple Cafe or River Roast?", ttft=0, duration=0)
    session = AgentSession[None](
        stt=stt,
        llm=FakeLLM(fake_responses=[reply]),
        tts=speech or FakeTTS(),
        vad=None,
        turn_detection=None,
        **session_kwargs,
    )
    session.input.audio = FakeAudioInput()
    session.output.audio = FakeAudioOutput()
    await session.start(agent, record=False)
    try:
        await action(session)
    finally:
        await session.aclose()


async def test_a_said_reply_is_paced_and_not_sent_again() -> None:
    stt = _PacedSTT()
    await _run(stt, _TimedAgent(), lambda s: s.say("Which one would you like?"))

    assert "".join(text for text, _ in stt.words) == "Which one would you like?"
    assert len(stt.words) > 2
    assert [end for _, end in stt.words] == [False] * (len(stt.words) - 1) + [True]
    assert stt.items == [("Which one would you like?", "")]


async def test_a_generated_reply_is_paced_and_not_sent_again() -> None:
    stt = _PacedSTT()
    await _run(stt, _TimedAgent(), lambda s: s.generate_reply(user_input="hi"))

    assert "".join(text for text, _ in stt.words) == "Maple Cafe or River Roast?"
    assert stt.items == [("Maple Cafe or River Roast?", "")]


async def test_a_reply_without_word_timings_is_left_for_the_whole_reply() -> None:
    stt = _PacedSTT()
    await _run(stt, _TimedAgent(timed=False), lambda s: s.say("Which one would you like?"))

    assert stt.words == []
    assert stt.items == [("Which one would you like?", "Which one would you like?")]


async def test_an_stt_without_a_lead_gets_no_paced_words() -> None:
    stt = _PacedSTT(lead=None)
    await _run(stt, _TimedAgent(), lambda s: s.say("Which one would you like?"))

    assert stt.words == []
    assert stt.items == [("Which one would you like?", "Which one would you like?")]


async def test_forward_chat_context_off_stops_pacing() -> None:
    stt = _PacedSTT()
    await _run(
        stt,
        _TimedAgent(),
        lambda s: s.say("Which one would you like?"),
        stt_context_options={"forward_chat_context": False},
    )

    assert stt.words == []


async def test_an_interrupted_reply_sends_only_the_words_that_were_heard() -> None:
    stt = _PacedSTT()

    async def interrupt(session: AgentSession) -> None:
        handle = session.say("one two three four five six seven eight")
        await asyncio.sleep(1.2)
        handle.interrupt()
        await handle

    await _run(stt, _TimedAgent(), interrupt)

    # heard for 1.2 s, and sent 0.7 s ahead of that
    assert "".join(text for text, _ in stt.words) == "one two three four"
    assert stt.words[-1][1] is True
    assert [end for _, end in stt.words].count(True) == 1


async def test_pacing_does_not_depend_on_the_transcription_output() -> None:
    stt = _PacedSTT()

    async def say_without_transcription(session: AgentSession) -> None:
        session.output.set_transcription_enabled(False)
        await session.say("Which one would you like?")

    await _run(stt, _TimedAgent(), say_without_transcription)

    assert "".join(text for text, _ in stt.words) == "Which one would you like?"


async def test_a_batch_tts_is_left_for_the_whole_reply() -> None:
    stt = _PacedSTT()
    speech = StreamAdapter(tts=FakeTTS(fake_audio_duration=3.0))
    agent = Agent(instructions="test")
    await _run(stt, agent, lambda s: s.say("Which one would you like?"), speech=speech)

    assert stt.words == []
    assert stt.items == [("Which one would you like?", "Which one would you like?")]


async def test_an_stt_that_starts_taking_replies_mid_session_gets_them() -> None:
    stt = _PacedSTT(lead=None)
    stt._capabilities.chat_context = False

    async def turn_on_between_replies(session: AgentSession) -> None:
        await session.say("Before.")
        stt._capabilities.chat_context = True
        await session.say("After.")

    await _run(stt, _TimedAgent(), turn_on_between_replies)

    assert stt.items == [("After.", "After.")]


async def test_forward_chat_context_off_keeps_replies_from_the_stt() -> None:
    stt = _PacedSTT(lead=None)
    await _run(
        stt,
        _TimedAgent(),
        lambda s: s.say("Which one would you like?"),
        stt_context_options={"forward_chat_context": False},
    )

    assert stt.items == []


async def test_replies_follow_an_stt_swapped_in_mid_session() -> None:
    first, second = _PacedSTT(), _PacedSTT()

    async def swap_between_replies(session: AgentSession) -> None:
        await session.say("Before.")
        session.current_agent.update_options(stt=second)
        await session.say("After.")

    await _run(first, _TimedAgent(), swap_between_replies)

    assert first.items == [("Before.", "")]
    assert second.items == [("After.", "")]
    assert "".join(text for text, _ in second.words) == "After."


async def test_a_part_of_a_reply_without_word_timings_still_reaches_the_stt() -> None:
    """A TTS can lose its timings between the parts of one reply, as a fallback TTS does."""
    stt = _PacedSTT()

    class TwoPartAgent(_TimedAgent):
        async def llm_node(self, chat_ctx: Any, tools: Any, model_settings: ModelSettings) -> Any:
            yield "Maple Cafe."
            yield FlushSentinel()
            yield "Or River Roast?"

        async def tts_node(
            self, text: AsyncIterable[str], model_settings: ModelSettings
        ) -> AsyncIterator[rtc.AudioFrame]:
            async for frame in super().tts_node(text, model_settings):
                yield frame
            self._timed = False

    await _run(stt, TwoPartAgent(), lambda s: s.generate_reply(user_input="hi"))

    assert "".join(text for text, _ in stt.words) == "Maple Cafe."
    assert stt.items == [("Maple Cafe.Or River Roast?", "Or River Roast?")]


async def test_an_stt_swapped_in_during_a_reply_gets_the_rest_of_it() -> None:
    first, second = _PacedSTT(), _PacedSTT()

    async def swap_during_reply(session: AgentSession) -> None:
        handle = session.say("one two three four five six seven eight")
        await asyncio.sleep(1.2)
        session.current_agent.update_options(stt=second)
        await handle

    await _run(first, _TimedAgent(), swap_during_reply)

    assert "".join(text for text, _ in first.words) == "one two three four"
    assert "".join(text for text, _ in second.words) == " five six seven eight"


async def test_an_stt_swapped_in_that_takes_no_agent_text_gets_none() -> None:
    first, second = _PacedSTT(), _PacedSTT(lead=None)

    async def swap_during_reply(session: AgentSession) -> None:
        handle = session.say("one two three four five six seven eight")
        await asyncio.sleep(1.2)
        session.current_agent.update_options(stt=second)
        await handle

    await _run(first, _TimedAgent(), swap_during_reply)

    assert second.words == []
