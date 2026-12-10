import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from actions import ActionController, supports_actions
from dotenv import find_dotenv, load_dotenv
from hold_music import hold_beats
from personas import Persona, compose_instructions, resolve_persona

from livekit.agents import (
    NOT_GIVEN,
    Agent,
    AgentServer,
    AgentSession,
    AudioConfig,
    BackgroundAudioPlayer,
    JobContext,
    RunContext,
    TurnHandlingOptions,
    cli,
    inference,
    llm as agents_llm,
)
from livekit.agents.llm import function_tool
from livekit.plugins import atmee, lemonslice, tavus
from livekit.rtc import RpcError, RpcInvocationData

load_dotenv(find_dotenv(usecwd=False))
logger = logging.getLogger("avatar")
server = AgentServer()

AnyAvatar = lemonslice.AvatarSession | tavus.AvatarSession | atmee.AvatarSession

# Atmee text mode: the LLM directs the avatar's face with tags that are never spoken
ATMEE_FACE_TAGS = (
    "You have a face. Show how you feel by writing <emotion:NAME> where your mood changes, "
    f"NAME being one of: {', '.join(atmee.EMOTIONS)}; it holds until the next one. At most "
    "once a reply, make a gesture by writing <gesture:WHAT:SECONDS> just before the words it "
    "goes with, WHAT being a few words (waves hello, nods slowly) and SECONDS 1 to 5. These "
    "tags are never spoken."
)


@dataclass
class State:
    persona: Persona
    avatar: AnyAvatar
    # lemonslice session id, used by the motion actions; tavus returns none
    session_id: str | None


class MotionAgent(Agent):
    def __init__(self, persona: Persona, actions: ActionController) -> None:
        super().__init__(
            instructions=compose_instructions(persona),
            tts=inference.TTS("cartesia/sonic-3.5", voice=persona.voice_id),
            chat_ctx=agents_llm.ChatContext.empty(),
        )
        self._actions = actions

    @function_tool
    async def wave(self) -> str:
        """Wave to the user. Only call when they explicitly ask you to wave."""
        return await self._actions.play("wave")

    @function_tool
    async def dance(self) -> str:
        """Dance for the user. Only call when they explicitly ask you to dance."""
        return await self._actions.play("dance")

    @function_tool
    async def turn(self) -> str:
        """Turn side to side. Only call when they explicitly ask you to turn."""
        return await self._actions.play("turn")


class EmotionAgent(Agent):
    """Agent that controls a Tavus avatar's facial emotion."""

    def __init__(self, persona: Persona, avatar: tavus.AvatarSession) -> None:
        super().__init__(
            instructions=compose_instructions(persona),
            tts=inference.TTS("cartesia/sonic-3.5", voice=persona.voice_id or NOT_GIVEN),
            chat_ctx=agents_llm.ChatContext.empty(),
        )
        self._avatar = avatar

    @function_tool
    async def set_emotion(self, context: RunContext, emotion: tavus.Emotion) -> str:
        """Set the facial emotion of your avatar. It stays until you set another one."""
        logger.info("setting avatar emotion to %s", emotion)
        await self._avatar.set_emotion(emotion)
        # returning a value makes the LLM reply after the call; with None the turn
        # ends silently whenever the model emits only this tool call
        return f"Your face now shows {emotion}."


class AtmeeAgent(Agent):
    """Agent that speaks with a Cartesia voice and sets the Atmee avatar's face from app code."""

    def __init__(self, persona: Persona, avatar: atmee.AvatarSession) -> None:
        super().__init__(
            instructions=compose_instructions(persona),
            tts=inference.TTS("cartesia/sonic-3.5", voice=persona.voice_id or NOT_GIVEN),
            chat_ctx=agents_llm.ChatContext.empty(),
        )
        self._avatar = avatar

    async def on_enter(self) -> None:
        # a v2 avatar shows these about 2 s later; a v1 avatar's face follows the
        # conversation on its own and ignores them
        self._avatar.set_emotion("warm")
        self._avatar.gesture("waves hello", seconds=2)


class AtmeeTextAgent(Agent):
    """Agent whose replies an Atmee avatar speaks in its own voice (text mode).

    Text mode needs a v2 avatar: with a v1 avatar each reply raises
    ``atmee.AtmeeStatusError`` (``code="avatar_has_no_voice"``).
    """

    def __init__(self, persona: Persona, avatar_id: str) -> None:
        super().__init__(
            instructions=f"{compose_instructions(persona)}\n\n{ATMEE_FACE_TAGS}",
            tts=atmee.TTS(avatar_id=avatar_id),
            # captions and chat history from the words the avatar spoke, without the tags
            use_tts_aligned_transcript=True,
            chat_ctx=agents_llm.ChatContext.empty(),
        )


def atmee_avatar_id(p: Persona) -> str:
    return p.avatar_id or os.environ["ATMEE_AVATAR_ID"]


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    meta = json.loads(ctx.job.metadata) if ctx.job.metadata else {}
    initial = resolve_persona(meta.get("set_avatar"))
    logger.info("starting session with persona %s", initial.id)

    session = AgentSession(
        stt=inference.STT("deepgram/nova-3"),
        llm=inference.LLM("google/gemini-3.5-flash"),
        turn_handling=TurnHandlingOptions(
            interruption={"resume_false_interruption": False},
        ),
    )

    def make_avatar(p: Persona) -> AnyAvatar:
        if p.provider == "tavus":
            return tavus.AvatarSession(face_id=p.face_id or NOT_GIVEN)
        if p.provider == "atmee":
            # wait for the avatar in start(), which allows for a cold start (a few minutes
            # for a v2 avatar after a quiet period); wait_for_join() gives up after 30 s
            return atmee.AvatarSession(
                avatar_id=atmee_avatar_id(p),
                wait_for="avatar_joined",
            )
        return lemonslice.AvatarSession(
            agent_image_url=p.image_url,
            agent_prompt=p.speaking_prompt,
            agent_idle_prompt=p.idle_prompt,
            idle_timeout=120,
            response_done_timeout=2,
        )

    actions = ActionController()
    ctx.add_shutdown_callback(actions.shutdown)

    def make_agent(p: Persona, avatar: AnyAvatar) -> Agent:
        if isinstance(avatar, tavus.AvatarSession):
            return EmotionAgent(p, avatar)
        if isinstance(avatar, atmee.AvatarSession):
            return AtmeeTextAgent(p, atmee_avatar_id(p)) if p.text_mode else AtmeeAgent(p, avatar)
        if supports_actions(p.id):
            return MotionAgent(p, actions)
        return Agent(
            instructions=compose_instructions(p),
            tts=inference.TTS("cartesia/sonic-3.5", voice=p.voice_id),
            chat_ctx=agents_llm.ChatContext.empty(),
        )

    # an Atmee avatar publishes its video once the agent is in the room
    await ctx.connect()
    avatar = make_avatar(initial)
    session_id = await avatar.start(session, room=ctx.room)
    state = State(persona=initial, avatar=avatar, session_id=session_id)
    await state.avatar.wait_for_join()

    waves = False
    if supports_actions(initial.id) and state.session_id:
        actions.set_session(state.session_id, initial.id)
        waves = True

    await session.start(agent=make_agent(initial, state.avatar), room=ctx.room)

    if waves:
        await actions.opening_wave()

    session.generate_reply(
        instructions=(
            f"It's your turn to speak first. Open with a single short greeting in "
            f"character as {initial.name} and then stop."
            + (" Do not call wave — you already waved." if waves else "")
        )
    )

    bg_audio = BackgroundAudioPlayer()
    await bg_audio.start(room=ctx.room, agent_session=session)

    @asynccontextmanager
    async def hold_music() -> AsyncIterator[None]:
        handle = bg_audio.play(AudioConfig(source=hold_beats(), fade_in=1.0, fade_out=0.4))
        try:
            yield
        finally:
            handle.stop()

    switch_lock = asyncio.Lock()

    @ctx.room.local_participant.register_rpc_method("set_avatar")
    async def set_avatar(data: RpcInvocationData) -> str:
        if switch_lock.locked():
            raise RpcError(
                RpcError.ErrorCode.APPLICATION_ERROR,
                "Still switching to the previous persona, please try again in a moment.",
            )

        new_persona = resolve_persona(json.loads(data.payload)["value"])

        async with switch_lock:
            if new_persona.id == state.persona.id:
                return json.dumps({"id": state.persona.id})

            logger.info("switching persona: %s -> %s", state.persona.id, new_persona.id)
            session.interrupt()

            async with hold_music():
                await actions.cancel()
                await state.avatar.aclose()
                state.avatar = make_avatar(new_persona)
                state.session_id = await state.avatar.start(session, room=ctx.room)
                await state.avatar.wait_for_join()
                session.update_agent(make_agent(new_persona, state.avatar))
                state.persona = new_persona
                if new_persona.provider == "lemonslice":
                    # Lemonslice's video pipeline needs a beat after wait_for_join
                    # before it actually consumes audio + emits frames.
                    await asyncio.sleep(1.2)

            waves = False
            if supports_actions(new_persona.id) and state.session_id:
                actions.set_session(state.session_id, new_persona.id)
                await actions.opening_wave()
                waves = True

            session.generate_reply(
                instructions=(
                    f"It's your turn to speak first. Open with a single short line in "
                    f"character as {state.persona.name} (acknowledge that you're who they "
                    "just picked) and then stop."
                    + (" Do not call wave — you already waved." if waves else "")
                )
            )

            return json.dumps({"id": state.persona.id})


if __name__ == "__main__":
    cli.run_app(server)
