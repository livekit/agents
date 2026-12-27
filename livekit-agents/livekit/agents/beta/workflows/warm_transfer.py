from __future__ import annotations

import asyncio
import contextlib
import os
from base64 import b64encode
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import quote
from xml.sax.saxutils import quoteattr

from livekit import api, rtc

from ... import llm, stt, tts, utils, vad
from ...job import DEFAULT_PARTICIPANT_KINDS, get_job_context
from ...llm.chat_context import Instructions
from ...llm.tool_context import ToolError, ToolFlag, function_tool
from ...log import logger
from ...types import NOT_GIVEN, NotGivenOr
from ...utils import is_given
from ...voice import room_io
from ...voice.agent import Agent, AgentTask
from ...voice.agent_session import AgentSession
from ...voice.background_audio import (
    AudioConfig,
    AudioSource,
    BackgroundAudioPlayer,
    BuiltinAudioClip,
    PlayHandle,
)
from .utils import WorkflowInstructions

if TYPE_CHECKING:
    import aiohttp

    from ...voice.turn import TurnDetectionMode, TurnHandlingOptions


def _resolve_human_agent_room_name(caller_room_name: str, override: str | None) -> str:
    if override is None:
        return f"{caller_room_name}-human-agent"
    if override == caller_room_name:
        raise ValueError("`room_name` must differ from the caller room name")
    return override


@dataclass
class WarmTransferResult:
    human_agent_identity: str


class WarmTransferTask(AgentTask[WarmTransferResult]):
    def __init__(
        self,
        sip_call_to: NotGivenOr[str] = NOT_GIVEN,
        *,
        sip_trunk_id: NotGivenOr[str | None] = NOT_GIVEN,
        sip_connection: NotGivenOr[api.SIPOutboundConfig] = NOT_GIVEN,
        sip_number: NotGivenOr[str] = NOT_GIVEN,
        sip_headers: NotGivenOr[dict[str, str]] = NOT_GIVEN,
        dtmf: NotGivenOr[str | None] = NOT_GIVEN,
        ringing_timeout: NotGivenOr[float | None] = NOT_GIVEN,
        room_name: NotGivenOr[str | None] = NOT_GIVEN,
        hold_audio: NotGivenOr[AudioSource | AudioConfig | list[AudioConfig] | None] = NOT_GIVEN,
        instructions: NotGivenOr[WorkflowInstructions | Instructions | str] = NOT_GIVEN,
        chat_ctx: NotGivenOr[llm.ChatContext] = NOT_GIVEN,
        turn_handling: NotGivenOr[TurnHandlingOptions] = NOT_GIVEN,
        turn_detection: NotGivenOr[TurnDetectionMode | None] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool | llm.Toolset]] = NOT_GIVEN,
        stt: NotGivenOr[stt.STT | None] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
        llm: NotGivenOr[llm.LLM | llm.RealtimeModel | None] = NOT_GIVEN,
        tts: NotGivenOr[tts.TTS | None] = NOT_GIVEN,
        allow_interruptions: NotGivenOr[bool] = NOT_GIVEN,
        # deprecated
        extra_instructions: str = "",
        target_phone_number: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Initialize a WarmTransferTask to dial a human agent via SIP.

        Args:
            sip_call_to: The phone number or SIP URI to dial for the human agent
                (e.g. ``"+15105550123"`` or ``"sip:user@example.com"``).
            sip_trunk_id: ID of a pre-configured LiveKit SIP outbound trunk used to
                originate the call. Falls back to the ``LIVEKIT_SIP_OUTBOUND_TRUNK``
                environment variable when not provided.
            sip_connection: Low-level SIP connection config (``api.SIPOutboundConfig``)
                for originating calls from a **custom SIP domain** instead of through a
                saved trunk. Use this when you need to specify a custom hostname,
                transport, or authentication credentials directly, bypassing the
                trunk-based configuration.
            dtmf: DTMF tones to send once the human agent's call is answered, e.g. to dial
                an extension or navigate an IVR menu (``"1234#"``). Insert ``w`` characters
                to pause ~0.5s each before/between digits (``"wwww1234#"`` waits ~2s, useful
                when the destination plays a greeting before accepting input).
            ringing_timeout: How long to wait, in seconds, for the human agent to answer
                before giving up on the call. When the timeout elapses the task completes
                with a ``ToolError`` and the caller conversation resumes.
            room_name: Custom name for the consultation room used to dial and brief
                the human agent. Defaults to ``<caller-room>-human-agent`` when omitted
                or ``None``. Must not be empty and must differ from the caller room name.
                The consultation room is deleted when the transfer completes, fails, or
                is cancelled.
            hold_audio: Audio played to the caller while they are on hold during the
                    transfer.
            turn_handling: Turn handling options for the conversation with the human agent.
            extra_instructions: Extra instructions to append to the base instructions
                that are used to summarize the conversation history.
        """

        if not is_given(instructions):
            instructions = WorkflowInstructions(persona=PERSONA, extra=extra_instructions)
        elif extra_instructions:
            logger.warning("`extra_instructions` will be ignored when `instructions` is provided")

        if isinstance(instructions, WorkflowInstructions):
            conversation_history = self._format_conversation_history(chat_ctx)
            instructions = instructions.resolve(
                template=INSTRUCTIONS_TEMPLATE,
                default_persona=PERSONA,
                _conversation_history=conversation_history,
            )

        assert isinstance(instructions, (str, Instructions))  # for type checking
        super().__init__(
            instructions=instructions,
            chat_ctx=NOT_GIVEN,  # don't pass the chat_ctx
            turn_handling=turn_handling,
            turn_detection=turn_detection,
            tools=tools or [],
            stt=stt,
            vad=vad,
            llm=llm,
            tts=tts,
            allow_interruptions=allow_interruptions,
        )

        self._caller_room: rtc.Room | None = None
        self._human_agent_sess: AgentSession | None = None
        self._human_agent_failed_fut: asyncio.Future[None] = asyncio.Future()
        self._human_agent_identity = "human-agent-sip"

        self._setup_origination(
            sip_call_to=sip_call_to,
            sip_trunk_id=sip_trunk_id,
            sip_connection=sip_connection,
            sip_number=sip_number,
            sip_headers=sip_headers,
            dtmf=dtmf,
            target_phone_number=target_phone_number,
        )
        self._ringing_timeout = ringing_timeout if is_given(ringing_timeout) else None
        if is_given(room_name) and room_name == "":
            raise ValueError("`room_name` must not be empty")
        self._room_name = room_name if is_given(room_name) else None

        # background audio and io
        self._background_audio = BackgroundAudioPlayer()
        self._hold_audio_handle: PlayHandle | None = None
        self._hold_audio = (
            hold_audio
            if is_given(hold_audio)
            else AudioConfig(BuiltinAudioClip.HOLD_MUSIC, volume=0.8)
        )

        self._original_io_state: dict[str, bool] = {}

    def _setup_origination(
        self,
        *,
        sip_call_to: NotGivenOr[str],
        sip_trunk_id: NotGivenOr[str | None],
        sip_connection: NotGivenOr[api.SIPOutboundConfig],
        sip_number: NotGivenOr[str],
        sip_headers: NotGivenOr[dict[str, str]],
        dtmf: NotGivenOr[str | None],
        target_phone_number: NotGivenOr[str],
    ) -> None:
        if target_phone_number:
            logger.warning("`target_phone_number` is deprecated, use `sip_call_to` instead")
            if not sip_call_to:
                sip_call_to = target_phone_number

        if not sip_call_to:
            raise ValueError("`sip_call_to` must be set")

        self._sip_call_to = sip_call_to
        self._sip_connection = sip_connection if is_given(sip_connection) else None
        if is_given(sip_trunk_id):
            self._sip_trunk_id = sip_trunk_id
        elif self._sip_connection is not None:
            # explicit sip_connection: don't override with the env var trunk
            self._sip_trunk_id = None
        else:
            self._sip_trunk_id = os.getenv("LIVEKIT_SIP_OUTBOUND_TRUNK", None)
        if self._sip_trunk_id is None and self._sip_connection is None:
            raise ValueError(
                "`LIVEKIT_SIP_OUTBOUND_TRUNK` environment variable, `sip_trunk_id`,"
                " or `sip_connection` must be set"
            )

        self._sip_number = (
            sip_number if is_given(sip_number) else os.getenv("LIVEKIT_SIP_NUMBER", "")
        )
        self._sip_headers = sip_headers if is_given(sip_headers) else {}
        self._dtmf = dtmf if is_given(dtmf) else None

    @staticmethod
    def _format_conversation_history(chat_ctx: NotGivenOr[llm.ChatContext]) -> str:
        if not is_given(chat_ctx) or not chat_ctx:
            return ""
        prev_convo = ""
        for msg in chat_ctx.messages():
            if msg.role not in ("user", "assistant"):
                continue
            if not msg.text_content:
                continue
            role = "Caller" if msg.role == "user" else "Assistant"
            prev_convo += f"{role}: {msg.text_content}\n"
        return prev_convo

    async def on_enter(self) -> None:
        job_ctx = get_job_context()
        self._caller_room = job_ctx.room

        try:
            _resolve_human_agent_room_name(self._caller_room.name, self._room_name)
        except ValueError:
            logger.exception("could not dial human agent")
            self._set_result(ToolError("could not dial human agent"))
            return

        # start the background audio
        if self._hold_audio is not None:
            await self._background_audio.start(room=self._caller_room)
            if self.done():
                # cancelled while the hold player was starting
                return
            self._hold_audio_handle = self._background_audio.play(self._hold_audio, loop=True)

        self._set_io_enabled(False)

        try:
            dial_human_agent_task = asyncio.create_task(self._dial_human_agent())
            done, _ = await asyncio.wait(
                (dial_human_agent_task, self._human_agent_failed_fut),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if dial_human_agent_task not in done:
                if self.done():
                    # cancelled while ringing; the finally below cancels the dial
                    return
                raise RuntimeError()

            human_agent_sess = dial_human_agent_task.result()
            if self.done():
                # cancelled as the human agent answered
                human_agent_sess.shutdown(drain=False)
                return

            self._human_agent_sess = human_agent_sess
            # let the human speak first

        except Exception:
            logger.exception("could not dial human agent")
            self._set_result(ToolError("could not dial human agent"))
            return

        finally:
            await utils.aio.cancel_and_wait(dial_human_agent_task)

    @function_tool(flags=ToolFlag.IGNORE_ON_ENTER)
    async def connect_to_caller(self) -> None:
        """Called when the human agent wants to connect to the caller."""
        logger.debug("connecting to caller")
        assert self._caller_room is not None

        await self._merge_calls()
        self._set_result(WarmTransferResult(human_agent_identity=self._human_agent_identity))

        # when the caller or human agent leaves the room, we'll delete the room
        self._caller_room.on("participant_disconnected", self._on_caller_participant_disconnected)

    @function_tool(flags=ToolFlag.IGNORE_ON_ENTER)
    async def decline_transfer(self, reason: str) -> None:
        """Handles the case when the human agent explicitly declines to connect to the caller.

        Args:
            reason: A short explanation of why the human agent declined to connect to the caller
        """
        self._set_result(ToolError(f"human agent declined to connect: {reason}"))

    @function_tool(flags=ToolFlag.IGNORE_ON_ENTER)
    async def voicemail_detected(self) -> None:
        """Called when the call reaches voicemail. Use this tool AFTER you hear the voicemail greeting"""
        self._set_result(ToolError("voicemail detected"))

    def _on_human_agent_room_close(self, reason: rtc.DisconnectReason.ValueType) -> None:
        logger.debug(
            "human agent's room closed",
            extra={"reason": rtc.DisconnectReason.Name(reason)},
        )
        with contextlib.suppress(asyncio.InvalidStateError):
            self._human_agent_failed_fut.set_result(None)

        self._set_result(ToolError(f"room closed: {rtc.DisconnectReason.Name(reason)}"))

    def _on_caller_participant_disconnected(self, participant: rtc.RemoteParticipant) -> None:
        if participant.kind not in DEFAULT_PARTICIPANT_KINDS:
            return

        logger.info(
            "participant disconnected from the caller room; closing",
            extra={"participant_identity": participant.identity},
        )

        assert self._caller_room is not None
        self._caller_room.off("participant_disconnected", self._on_caller_participant_disconnected)
        job_ctx = get_job_context()
        job_ctx.delete_room(room_name=self._caller_room.name)

    def cancel(self) -> None:
        """Stop dialing, end the human agent's session if it's up, and complete with a ToolError."""
        # a closing session waits for on_enter, so wake it here
        with contextlib.suppress(asyncio.InvalidStateError):
            self._human_agent_failed_fut.set_result(None)
        self._set_result(ToolError(f"AgentTask {self.id} is cancelled"))
        super().cancel()

    def _set_result(self, result: WarmTransferResult | Exception) -> None:
        if self.done():
            return

        if self._human_agent_sess:
            self._human_agent_sess.shutdown()
            self._human_agent_sess = None

        if self._hold_audio_handle:
            self._hold_audio_handle.stop()
            self._hold_audio_handle = None

        self._set_io_enabled(True)
        self.complete(result)

    async def _dial_human_agent(self) -> AgentSession:
        assert self._caller_room is not None

        job_ctx = get_job_context()
        ws_url = job_ctx._info.url

        # create a new room for the human agent
        human_agent_room_name = _resolve_human_agent_room_name(
            self._caller_room.name, self._room_name
        )
        room = rtc.Room()
        token = await job_ctx.create_participant_token(
            identity=self._caller_room.local_participant.identity,
            kind="agent",
            grants=api.VideoGrants(
                room_join=True,
                room=human_agent_room_name,
                can_update_own_metadata=True,
                can_publish=True,
                can_subscribe=True,
            ),
        )

        logger.debug(
            "connecting to human agent room",
            extra={"ws_url": ws_url, "human_agent_room_name": human_agent_room_name},
        )
        agent_turn_handling = self._turn_handling.copy()
        if is_given(self.turn_detection):
            agent_turn_handling["turn_detection"] = self.turn_detection
        session_turn_handling = agent_turn_handling.copy()
        if "turn_detection" not in session_turn_handling:
            caller_turn_detection = self.session.turn_detection
            if caller_turn_detection is not None:
                session_turn_handling["turn_detection"] = caller_turn_detection

        human_agent_sess: AgentSession = AgentSession(
            vad=self.session.vad or NOT_GIVEN,
            llm=self.session.llm or NOT_GIVEN,
            stt=self.session.stt or NOT_GIVEN,
            tts=self.session.tts or NOT_GIVEN,
            turn_handling=session_turn_handling,
        )
        # create a copy of this AgentTask
        human_agent_agent = Agent(
            instructions=self.instructions,
            turn_handling=agent_turn_handling,
            stt=self.stt,
            vad=self.vad,
            llm=self.llm,
            tts=self.tts,
            tools=self.tools,
            chat_ctx=self.chat_ctx,
        )
        try:
            await room.connect(ws_url, token)
            # Resume the caller conversation if the human agent hangs up.
            room.on("disconnected", self._on_human_agent_room_close)

            await human_agent_sess.start(
                agent=human_agent_agent,
                room=room,
                room_options=room_io.RoomOptions(
                    close_on_disconnect=True,
                    delete_room_on_close=True,
                    participant_identity=self._human_agent_identity,
                ),
                record=False,  # TODO: support recording on multiple sessions?
            )
            await self._originate_human_agent(
                room_name=human_agent_room_name,
                identity=self._human_agent_identity,
                room=room,
            )
        except BaseException:
            room.off("disconnected", self._on_human_agent_room_close)
            human_agent_sess.shutdown(drain=False)
            with contextlib.suppress(Exception):
                await room.disconnect()
            raise

        return human_agent_sess

    async def _originate_human_agent(
        self, *, room_name: str, identity: str, room: rtc.Room
    ) -> None:
        job_ctx = get_job_context()
        sip_request = api.CreateSIPParticipantRequest(
            sip_trunk_id=self._sip_trunk_id,
            sip_call_to=self._sip_call_to,
            room_name=room_name,
            participant_identity=identity,
            wait_until_answered=True,
            sip_number=self._sip_number or None,
            headers=self._sip_headers,
            dtmf=self._dtmf or "",
        )
        if self._ringing_timeout is not None:
            sip_request.ringing_timeout.FromNanoseconds(int(self._ringing_timeout * 1e9))
        if self._sip_connection is not None:
            sip_request.trunk.CopyFrom(self._sip_connection)
        await job_ctx.api.sip.create_sip_participant(sip_request)

    async def _merge_calls(self) -> None:
        assert self._caller_room is not None
        assert self._human_agent_sess is not None

        job_ctx = get_job_context()
        human_agent_room = self._human_agent_sess.room_io.room
        # we no longer care about the human agent session. it's supposed to be over
        human_agent_room.off("disconnected", self._on_human_agent_room_close)

        logger.debug(
            "moving human agent to caller room",
            extra={
                "participant_identity": self._human_agent_identity,
                "room_name": self._caller_room.name,
            },
        )
        await job_ctx.api.room.move_participant(
            api.MoveParticipantRequest(
                room=human_agent_room.name,
                identity=self._human_agent_identity,
                destination_room=self._caller_room.name,
            )
        )

    def _set_io_enabled(self, enabled: bool) -> None:
        if self._activity is None:
            return

        input = self.session.input
        output = self.session.output

        if not self._original_io_state:
            self._original_io_state = {
                "audio_input": input.audio_enabled,
                "video_input": input.video_enabled,
                "audio_output": output.audio_enabled,
                "transcription_output": output.transcription_enabled,
                "video_output": output.video_enabled,
            }

        if input.audio:
            input.set_audio_enabled(enabled and self._original_io_state["audio_input"])
        if input.video:
            input.set_video_enabled(enabled and self._original_io_state["video_input"])
        if output.audio:
            output.set_audio_enabled(enabled and self._original_io_state["audio_output"])
        if output.transcription:
            output.set_transcription_enabled(
                enabled and self._original_io_state["transcription_output"]
            )
        if output.video:
            output.set_video_enabled(enabled and self._original_io_state["video_output"])


# Twilio reports no-answer/failure only via async status webhooks (not consumed here),
# so cap the wait to keep an unanswered transfer from hanging the caller
_TWILIO_RINGING_TIMEOUT = 30.0
_TWILIO_API_BASE = "https://api.twilio.com/2010-04-01"


class _TwilioAPIError(RuntimeError):
    def __init__(self, status: int, code: int | None) -> None:
        self.status = status
        self.code = code
        super().__init__(
            f"Twilio request failed (HTTP {status}, code {code if code is not None else 'unknown'})"
        )


class TwilioConnectorWarmTransferTask(WarmTransferTask):
    def __init__(
        self,
        phone_number: str,
        *,
        twilio_from_number: str,
        twilio_account_sid: NotGivenOr[str] = NOT_GIVEN,
        twilio_auth_token: NotGivenOr[str] = NOT_GIVEN,
        twilio_call_token: NotGivenOr[str] = NOT_GIVEN,
        original_caller_number: NotGivenOr[str] = NOT_GIVEN,
        ringing_timeout: NotGivenOr[float | None] = NOT_GIVEN,
        room_name: NotGivenOr[str | None] = NOT_GIVEN,
        hold_audio: NotGivenOr[AudioSource | AudioConfig | list[AudioConfig] | None] = NOT_GIVEN,
        instructions: NotGivenOr[WorkflowInstructions | Instructions | str] = NOT_GIVEN,
        chat_ctx: NotGivenOr[llm.ChatContext] = NOT_GIVEN,
        turn_handling: NotGivenOr[TurnHandlingOptions] = NOT_GIVEN,
        turn_detection: NotGivenOr[TurnDetectionMode | None] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool | llm.Toolset]] = NOT_GIVEN,
        stt: NotGivenOr[stt.STT | None] = NOT_GIVEN,
        vad: NotGivenOr[vad.VAD | None] = NOT_GIVEN,
        llm: NotGivenOr[llm.LLM | llm.RealtimeModel | None] = NOT_GIVEN,
        tts: NotGivenOr[tts.TTS | None] = NOT_GIVEN,
        allow_interruptions: NotGivenOr[bool] = NOT_GIVEN,
        extra_instructions: str = "",
    ) -> None:
        """Dial a human agent using Twilio's Calls API and the LiveKit Twilio Connector.

        Args:
            phone_number: The human agent's phone number to dial.
            twilio_from_number: Agent/business Twilio number or verified caller ID.
                Used when no token is supplied and for the caller-ID rejection fallback.
            twilio_account_sid: Twilio account SID. Defaults to ``TWILIO_ACCOUNT_SID``.
            twilio_auth_token: Twilio auth token. Defaults to ``TWILIO_AUTH_TOKEN``.
            twilio_call_token: Nonempty ``CallToken`` from the inbound call's validated
                webhook, letting Twilio place the outbound call from the original
                caller's number. Requires ``original_caller_number``.
                Keep it in server-side state for that call, outside prompts, logs and
                participant attributes.
            original_caller_number: The inbound call's ``From``. Used as the outbound
                caller ID only together with a nonempty ``twilio_call_token``; otherwise
                ``twilio_from_number`` is used.

        Note:
            If Twilio rejects the preserved caller ID (HTTP 400 with error 21210 or
            21212), the call is retried once from ``twilio_from_number`` without the
            token. Other failures propagate without a retry to avoid duplicate calls.
            Other arguments have the same meaning as in ``WarmTransferTask``.
        """
        self._phone_number = phone_number
        self._twilio_from_number = twilio_from_number
        self._twilio_call_token = twilio_call_token
        self._original_caller_number = original_caller_number
        self._twilio_account_sid = (
            twilio_account_sid
            if is_given(twilio_account_sid)
            else os.getenv("TWILIO_ACCOUNT_SID", "")
        )
        self._twilio_auth_token = (
            twilio_auth_token if is_given(twilio_auth_token) else os.getenv("TWILIO_AUTH_TOKEN", "")
        )
        if not self._twilio_account_sid or not self._twilio_auth_token:
            raise ValueError(
                "Twilio credentials are required: pass `twilio_account_sid` and"
                " `twilio_auth_token` or set the TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN"
                " environment variables"
            )
        if (
            is_given(twilio_call_token)
            and twilio_call_token
            and (not is_given(original_caller_number) or not original_caller_number)
        ):
            raise ValueError("twilio_call_token requires original_caller_number")
        super().__init__(
            ringing_timeout=(
                ringing_timeout if is_given(ringing_timeout) else _TWILIO_RINGING_TIMEOUT
            ),
            room_name=room_name,
            hold_audio=hold_audio,
            instructions=instructions,
            chat_ctx=chat_ctx,
            turn_handling=turn_handling,
            turn_detection=turn_detection,
            tools=tools,
            stt=stt,
            vad=vad,
            llm=llm,
            tts=tts,
            allow_interruptions=allow_interruptions,
            extra_instructions=extra_instructions,
        )
        self._twilio_tasks = utils.aio.TaskSet()

    def _setup_origination(self, **_: object) -> None:
        pass  # dials via the Twilio connector; no SIP config needed

    async def _twilio_request(
        self, session: aiohttp.ClientSession, path: str, data: dict[str, str]
    ) -> dict[str, Any]:
        account_sid = quote(self._twilio_account_sid, safe="")
        auth = b64encode(f"{self._twilio_account_sid}:{self._twilio_auth_token}".encode()).decode()
        async with session.post(
            f"{_TWILIO_API_BASE}/Accounts/{account_sid}{path}",
            headers={"Authorization": f"Basic {auth}"},
            data=data,
            allow_redirects=False,
        ) as response:
            try:
                body = await response.json(content_type=None)
            except ValueError:
                body = {}
            if not isinstance(body, dict):
                body = {}
            if not 200 <= response.status < 300:
                code = body.get("code")
                raise _TwilioAPIError(response.status, code if isinstance(code, int) else None)
            return body

    async def _originate_human_agent(
        self, *, room_name: str, identity: str, room: rtc.Room
    ) -> None:
        session = utils.http_context.http_session()
        call_options: dict[str, str] = {}
        dial_from = self._twilio_from_number
        if is_given(self._twilio_call_token) and self._twilio_call_token:
            assert is_given(self._original_caller_number)
            call_options["CallToken"] = self._twilio_call_token
            dial_from = self._original_caller_number

        job_ctx = get_job_context()
        resp = await job_ctx.api.connector.connect_twilio_call(
            api.ConnectTwilioCallRequest(
                twilio_call_direction=api.ConnectTwilioCallRequest.TwilioCallDirection.TWILIO_CALL_DIRECTION_OUTBOUND,
                room_name=room_name,
                participant_identity=identity,
            )
        )
        twiml = (
            f"<Response><Connect><Stream url={quoteattr(resp.connect_url)}/></Connect></Response>"
        )

        # Retain late results without delaying cancellation or using process-global state.
        tasks = self._twilio_tasks

        async def create_call(from_number: str, **options: str) -> str:
            call = await self._twilio_request(
                session,
                "/Calls.json",
                {"To": self._phone_number, "From": from_number, "Twiml": twiml, **options},
            )
            sid = call.get("sid")
            if not isinstance(sid, str) or not sid:
                raise RuntimeError("Twilio call creation returned no call SID")
            return sid

        async def cancel_when_created(pending: asyncio.Task[str]) -> None:
            try:
                sid = await pending
            except Exception:
                return
            path = f"/Calls/{quote(sid, safe='')}.json"
            try:
                try:
                    await self._twilio_request(session, path, {"Status": "canceled"})
                except _TwilioAPIError as error:
                    if error.status != 400 or error.code != 21220:
                        raise
                    # The call was answered before cancellation reached Twilio.
                    await self._twilio_request(session, path, {"Status": "completed"})
            except Exception:
                logger.warning("failed to cancel Twilio call")

        pending = tasks.create_task(create_call(dial_from, **call_options))
        try:
            try:
                await asyncio.shield(pending)
            except _TwilioAPIError as error:
                # 21210 = unverified From; 21212 = invalid From. Neither creates a call.
                if (
                    not self._twilio_call_token
                    or error.status != 400
                    or error.code not in (21210, 21212)
                ):
                    raise
                logger.warning(
                    "Twilio rejected preserved caller ID; retrying with business caller ID"
                )
                pending = tasks.create_task(create_call(self._twilio_from_number))
                await asyncio.shield(pending)
            await self._wait_for_human_agent(room=room, identity=identity)
        except BaseException:
            # Twilio can create the call after the transfer is canceled.
            tasks.create_task(cancel_when_created(pending))
            raise

    async def _wait_for_human_agent(self, *, room: rtc.Room, identity: str) -> None:
        # the connector publishes the supervisor's track only after the call is answered
        published = asyncio.Event()

        def _published(p: rtc.RemoteParticipant) -> bool:
            return p.identity == identity and any(
                pub.kind == rtc.TrackKind.KIND_AUDIO for pub in p.track_publications.values()
            )

        def _on_track_published(pub: rtc.RemoteTrackPublication, p: rtc.RemoteParticipant) -> None:
            if _published(p):
                published.set()

        def _on_connected(p: rtc.RemoteParticipant) -> None:
            if _published(p):
                published.set()

        room.on("track_published", _on_track_published)
        room.on("participant_connected", _on_connected)
        try:
            existing = room.remote_participants.get(identity)
            if existing is not None and _published(existing):
                published.set()
            await asyncio.wait_for(published.wait(), timeout=self._ringing_timeout)
        except asyncio.TimeoutError as e:
            raise ToolError("supervisor did not answer") from e
        finally:
            room.off("track_published", _on_track_published)
            room.off("participant_connected", _on_connected)


# instructions
PERSONA = """\
# Identity

You are an agent that is reaching out to a human agent for help. There has been a previous conversation
between you and a caller, the conversation history is included below.

# Goal

Your main goal is to give the human agent sufficient context about why the caller had called in,
so that the human agent could gain sufficient knowledge to help the caller directly."""

INSTRUCTIONS_TEMPLATE = """\
{persona}

# Context

In the conversation, user refers to the human agent, caller refers to the person who's transcript is included.
Remember, you are not speaking to the caller right now, you are speaking to the human agent.

## Conversation history with caller
{_conversation_history}
## End of conversation history with caller

Once the human agent has confirmed, you should call the tool `connect_to_caller` to connect them to the caller.

You are talking to the human agent now, start by giving them a summary of the conversation so far, and answer any questions they might have.

{extra}
"""
