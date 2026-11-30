import json
import logging
from dataclasses import dataclass, field
from types import SimpleNamespace

from livekit.agents import llm

import call_summary
from call_summary import SUMMARY_ATTRIBUTE, CallSummary, markdown_list


@dataclass
class FakeParticipant:
    attributes: dict[str, str] = field(default_factory=dict)

    async def set_attributes(self, attributes: dict[str, str]) -> None:
        self.attributes.update(attributes)


@dataclass
class FakeRoom:
    local_participant: FakeParticipant = field(default_factory=FakeParticipant)


@dataclass
class FakeSession:
    history: llm.ChatContext = field(default_factory=llm.ChatContext.empty)

    def on(self, event, callback):
        pass


class FakeReply:
    def __init__(self, text: str) -> None:
        self.text = text

    async def collect(self):
        return self


class FakeLLM:
    def __init__(self, reply: dict) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def chat(self, *, chat_ctx, response_format):
        self.prompts.append(chat_ctx.items[-1].text_content)
        reply = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return FakeReply(reply)


def summary_for(
    *turns: tuple[str, str], reply: dict | str
) -> tuple[CallSummary, FakeRoom, FakeLLM]:
    session = FakeSession()
    for role, text in turns:
        session.history.add_message(role=role, content=text)
    room, model = FakeRoom(), FakeLLM(reply)
    return CallSummary(session, room, llm=model), room, model


async def test_finish_publishes_name_role_and_summary():
    summary, room, model = summary_for(
        ("assistant", "Hi, I'm Morgan. Who are you?"),
        ("user", "I'm Shane, I run a foot clinic. We went with Vapi."),
        reply={
            "name": "Shane",
            "role": None,
            "points": ["Runs a foot clinic.", "Chose Vapi."],
        },
    )
    await summary.finish()
    published = json.loads(room.local_participant.attributes[SUMMARY_ATTRIBUTE])
    assert published == {
        "name": "Shane",
        "role": None,
        "summary": "- Runs a foot clinic.\n- Chose Vapi.",
    }
    assert "Interviewee: I'm Shane" in model.prompts[0]


async def test_nothing_is_published_before_the_interviewee_speaks():
    summary, room, model = summary_for(
        ("assistant", "Hi, I'm Morgan. Who are you?"),
        reply={"name": None, "role": None, "points": []},
    )
    await summary.finish()
    assert room.local_participant.attributes == {} and model.prompts == []


def test_points_become_one_markdown_bullet_each():
    points = ["- Already a bullet.", "Spans\ntwo lines.", "  ", "* Starred."]
    assert (
        markdown_list(points) == "- Already a bullet.\n- Spans two lines.\n- Starred."
    )


async def test_the_interviewees_last_answer_refreshes_the_summary(monkeypatch):
    monkeypatch.setattr(call_summary, "SETTLE_SECONDS", 0)
    summary, room, _ = summary_for(
        ("assistant", "Anything else you'd like the team to hear?"),
        ("user", "Yes: the SIP guide is why we switched."),
        reply={
            "name": None,
            "role": None,
            "points": ["The SIP guide made them switch."],
        },
    )
    summary._on_item(SimpleNamespace(item=summary._session.history.items[-1]))
    await summary._task
    published = json.loads(room.local_participant.attributes[SUMMARY_ATTRIBUTE])
    assert published["summary"] == "- The SIP guide made them switch."


async def test_a_failed_summary_logs_no_call_content(caplog):
    summary, room, _ = summary_for(
        ("user", "I'm Shane from Foot Doctor Spot."),
        reply="Shane from Foot Doctor Spot, not JSON",
    )
    with caplog.at_level(logging.WARNING, logger="call-summary"):
        await summary.finish()
    assert room.local_participant.attributes == {}
    assert [r.getMessage() for r in caplog.records] == [
        "call summary failed: ValidationError"
    ]
    assert all(r.exc_info is None for r in caplog.records)
