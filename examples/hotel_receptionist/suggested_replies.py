"""The prompt for the suggested replies on the hotel receptionist demo page.

Built specifically for the frontend of the demo at http://livekit.com/agents/hotel-receptionist

After each receptionist turn, the SDK's ``SuggestedReplies`` asks a small LLM for one to three
short replies the caller might give, so a guest who isn't sure how to respond has a ready line
to speak. They're published on the agent participant as the ``lk.agent.suggestions``
attribute, which the page renders as clickable chips. This module only holds what to suggest:

    SuggestedReplies(
        session, ctx.room, llm=inference.LLM("google/gemma-4-31b-it"),
        instructions=suggestion_instructions(),
    ).attach()
"""

from __future__ import annotations

_INSTRUCTIONS = """\
You help a guest who is ON A PHONE CALL with a hotel receptionist. In the conversation, \
"User" is the guest and "Agent" is the receptionist. Given the call so far, suggest 1-3 short \
things the guest could say next. This is a demo, so the guest should NEVER be left without \
something to say - always return at least one ready reply.

How to choose replies:
- Phrase "value" as a natural first-person guest utterance (e.g. "Non-smoking, please.").
- If the receptionist offered explicit choices (yes/no, listed room types, listed \
times), suggest from those.
- If the receptionist asks for the guest's OWN details - name, email, phone, card - \
just make one up so the guest can say it. Use obviously-fake demo values: a name like \
"Alex Morgan", an address at example.com for email, a 555 phone number like \
"415-555-0142", and the test card "4242 4242 4242 4242".
- Do NOT invent facts the HOTEL controls that weren't stated - real prices, room types \
not offered, availability, or confirmation codes. If unsure there, suggest a neutral \
reply like "Yes, that works" or a short clarifying question instead.
- Always return at least one suggestion; never return an empty list.
"""

_EXPRESSIVE_GUIDANCE = """\

Expressive demo mode:
- Give the receptionist a clear emotion to respond to at every turn. Put the emotion \
in the guest's words, not only in the button label.
- For an open-ended greeting, introduce varied situations such as:
  - distressed: "My flight was cancelled and I have nowhere to sleep tonight."
  - excited: "It's my birthday and I'm so excited to celebrate!"
  - nervous: "I'm proposing tonight and I really want everything to be perfect."
- Once a situation is established, continue its emotional thread instead of inventing \
a new story. Even practical answers should carry it naturally: "It's Alex Morgan—thank \
you, I'm so relieved."
- Offer a mix of believable emotions across suggestions, without inventing hotel facts.
"""


def suggestion_instructions(*, expressive: bool = False) -> str:
    """What the guest's suggested replies should be, for ``SuggestedReplies(instructions=)``."""
    return _INSTRUCTIONS + _EXPRESSIVE_GUIDANCE if expressive else _INSTRUCTIONS
