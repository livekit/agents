from __future__ import annotations

import asyncio
import base64
import io
import os
import sys
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qs, urlparse

import aiohttp
import numpy as np
from loguru import logger as _logger
from PIL import Image

from livekit import api, rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    AgentSession,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    NotGivenOr,
    get_job_context,
    utils,
)
from livekit.agents.telemetry.trace_types import ATTR_ERROR_TYPE, ATTR_LK_ERROR
from livekit.agents.types import ATTRIBUTE_PUBLISH_ON_BEHALF
from livekit.agents.voice.avatar import (
    AudioSegmentEnd,
    AvatarOptions,
    AvatarRunner,
    AvatarSession as BaseAvatarSession,
    DataStreamAudioOutput,
    QueueAudioOutput,
    VideoGenerator,
)

from .log import logger

if TYPE_CHECKING:
    from bithuman import AsyncBithuman

_logger.remove()
_logger.add(sys.stdout, level="INFO")


_AVATAR_AGENT_IDENTITY = "bithuman-avatar-agent"
_AVATAR_AGENT_NAME = "bithuman-avatar-agent"

# The avatar models a cloud session may ask for, in BitHuman's own spelling.
# "expression"/"essence" are the first-generation names and keep resolving to
# the first-generation engines; "expression-2"/"essence-2" name the current
# ones. The server validates this string and refuses an unknown one, so a typo
# is an error at session start rather than a different engine rendering.
BitHumanModel = Literal["expression", "essence", "expression-2", "essence-2"]


def _is_valid_base64(s: str) -> bool:
    """
    Strictly validate if a string is valid base64 encoded data.

    Args:
        s: String to validate

    Returns:
        True if the string is valid base64, False otherwise
    """
    import re

    # Base64 strings should only contain A-Z, a-z, 0-9, +, /, and = for padding
    # Remove whitespace for validation
    s_clean = s.strip().replace(" ", "").replace("\n", "").replace("\r", "").replace("\t", "")

    # Check if string is empty after cleaning
    if not s_clean:
        return False

    # Base64 strings must have length that is a multiple of 4 (after padding)
    # Padding can be 0, 1, or 2 '=' characters
    if len(s_clean) % 4 != 0:
        return False

    # Check if string contains only valid base64 characters
    base64_pattern = re.compile(r"^[A-Za-z0-9+/]*={0,2}$")
    if not base64_pattern.match(s_clean):
        return False

    # Try to decode and verify it doesn't raise an exception
    try:
        decoded = base64.b64decode(s_clean)
        # Additional check: decoded data should not be empty
        return len(decoded) > 0
    except Exception:
        return False


class BitHumanException(Exception):
    """Exception for BitHuman errors"""


class AvatarSession(BaseAvatarSession):
    """A bitHuman avatar session"""

    def __init__(
        self,
        *,
        api_url: NotGivenOr[str] = NOT_GIVEN,
        api_secret: NotGivenOr[str] = NOT_GIVEN,
        api_token: NotGivenOr[str] = NOT_GIVEN,
        model: NotGivenOr[BitHumanModel] = NOT_GIVEN,
        model_path: NotGivenOr[str | None] = NOT_GIVEN,
        runtime: NotGivenOr[AsyncBithuman | None] = NOT_GIVEN,
        avatar_image: NotGivenOr[Image.Image | str] = NOT_GIVEN,
        avatar_id: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        avatar_participant_identity: NotGivenOr[str] = NOT_GIVEN,
        avatar_participant_name: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """
        Initialize a bitHuman avatar session.

        Args:
            api_url: The bitHuman API URL. Defaults to ``BITHUMAN_API_URL``, then to
                ``https://auth.api.bithuman.ai/v1/runtime-tokens/request``.
            api_secret: The bitHuman API secret. Defaults to ``BITHUMAN_API_SECRET``.
                In cloud mode this value is sent to the avatar in the avatar
                participant's attributes, which every participant in the room can
                read: pass a one-hour token minted with
                ``POST https://api.bithuman.ai/v1/runtime-tokens/mint``
                (``"scope": "livekit-cloud"``) instead of your account secret.
            api_token: A bitHuman runtime token. Defaults to ``BITHUMAN_API_TOKEN``.
                Local mode accepts it in place of ``api_secret``; the default cloud
                endpoint does not use it.
            model: The model to pin a cloud session to (see Model Types). Not used in
                local mode, where the ``.imx`` file determines the model.
            model_path: Path to a bitHuman ``.imx`` model file, for local mode.
                Defaults to ``BITHUMAN_MODEL_PATH``.
            runtime: An existing ``AsyncBithuman`` runtime to reuse in local mode.
            avatar_image: A portrait for a cloud photo session (Expression 1 only): a
                PIL image, a local file path, an ``http(s)`` URL or base64-encoded
                image data.
            avatar_id: The code of a bitHuman agent to render in cloud mode.
            conn_options: Retry and timeout options for the cloud session request.
            avatar_participant_identity: The avatar participant identity to use.
            avatar_participant_name: The avatar participant name to use.

        Model Types:
            bitHuman has two model families, Essence and Expression, each in two
            generations. In cloud mode the name is sent to bitHuman with the session, so
            the model you name is the model that renders:

            - **essence-2** (Essence 2): a photoreal person, created from one portrait.

            - **expression-2** (Expression 2): any character, including people, animals
              and cartoons, created from one portrait.

            - **essence** / **expression**: the first generation, Essence 1 and
              Expression 1. They keep working unchanged; Expression 1 runs in the
              bitHuman cloud only.

            Naming a model is OPTIONAL and it is a pin, not a hint: an avatar has to have
            been prepared for the model you ask for, and bitHuman refuses the session
            (naming the models that avatar can be served as) if it has not. Leave ``model``
            unset and nothing is sent, so bitHuman resolves the avatar exactly as it did
            before this parameter existed — which is why adding it changes nothing for
            sessions that do not use it.

        Parameter Combinations:
            The following parameter combinations determine the avatar mode and behavior:

            1. **Local Mode (neither avatar_image nor avatar_id provided)**:
               - `model_path`: an Essence 2, Expression 2 or Essence 1 ``.imx`` file,
                 rendered inside this process by the bitHuman SDK, with no GPU
                 required. Expression 2 files need ``pip install "bithuman[expression-2]"``.
               - `model` is not used: the file determines the model
               - Requires BITHUMAN_API_SECRET or BITHUMAN_API_TOKEN

            2. **Cloud Mode with avatar_image**:
               - `avatar_image`: a portrait animated with no agent, on Expression 1 only;
                 bitHuman refuses a photo session on any other model. To use Essence 2
                 or Expression 2, create an agent from the photo and pass `avatar_id`.

            3. **Cloud Mode with avatar_id**:
               - `avatar_id`: the code of an existing bitHuman agent
               - `model`: optional. Name any of the four models above to pin the
                 session to it; leave it unset and bitHuman picks the model the
                 avatar is prepared for, exactly as before this parameter existed.

            Cloud mode also needs LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET (or
            the matching ``start()`` arguments) to create the avatar's room token.
        """
        super().__init__()
        self._api_url = (
            api_url
            or os.getenv("BITHUMAN_API_URL")
            or "https://auth.api.bithuman.ai/v1/runtime-tokens/request"
        )
        self._api_secret = api_secret or os.getenv("BITHUMAN_API_SECRET")
        self._api_token = api_token or os.getenv("BITHUMAN_API_TOKEN")
        self._model_path = model_path or os.getenv("BITHUMAN_MODEL_PATH")
        self._avatar_id = avatar_id
        self._avatar_participant_identity = avatar_participant_identity or _AVATAR_AGENT_IDENTITY
        self._avatar_participant_name = avatar_participant_name or _AVATAR_AGENT_NAME

        # set default mode based on model_path, avatar_image or avatar_id presence
        self._mode = (
            "cloud" if utils.is_given(avatar_image) or utils.is_given(avatar_id) else "local"
        )
        # ★KEPT RAW, on purpose. An earlier draft normalised NOT_GIVEN to "essence"
        # here. That is wrong in a way that only shows up for existing users: the
        # signature used to default to "essence", so normalising made the plugin
        # send `model: "essence"` on EVERY session, including ones whose caller
        # never named a model. Before this PR nothing was sent and the server chose
        # the generation; after it, an avatar prepared only as essence-2 would be
        # told "essence" and REFUSED (the API answers 400 naming what the avatar
        # can be served as). So the sentinel survives to the request, where it
        # means "do not name a model" — and `str()` is never called on it.
        self._model = model

        # validate mode-specific requirements
        if self._mode == "local":
            if self._model_path is None:
                raise BitHumanException(
                    "`model_path` or BITHUMAN_MODEL_PATH env must be set for local mode"
                )
            if self._api_secret is None and self._api_token is None:
                raise BitHumanException(
                    "BITHUMAN_API_SECRET or BITHUMAN_API_TOKEN are required for local mode"
                )
        elif self._mode == "cloud":
            if not utils.is_given(avatar_image) and not utils.is_given(avatar_id):
                raise BitHumanException("`avatar_image` or `avatar_id` must be set for cloud mode")
            if self._api_secret is None:
                raise BitHumanException("BITHUMAN_API_SECRET are required for cloud mode")
            if self._api_url is None:
                raise BitHumanException("BITHUMAN_API_URL are required for cloud mode")

        self._avatar_image: Image.Image | str | None = None
        if isinstance(avatar_image, Image.Image):
            self._avatar_image = avatar_image
        elif isinstance(avatar_image, str):
            if os.path.exists(avatar_image):
                self._avatar_image = Image.open(avatar_image)
            elif avatar_image.startswith(("http://", "https://")):
                self._avatar_image = avatar_image
            elif _is_valid_base64(avatar_image):
                self._avatar_image = avatar_image
            else:
                raise BitHumanException(f"Invalid avatar image: {avatar_image}")

        self._conn_options = conn_options
        self._http_session: aiohttp.ClientSession | None = None
        self._avatar_runner: AvatarRunner | None = None
        self._runtime: AsyncBithuman | None = runtime or None

    @property
    def _is_expression_model(self) -> bool:
        """True for every generation of the expression family.

        Read in two places — the custom-endpoint request format and the legacy
        ``mode`` field — and it must give the same answer in both, or a session
        is dispatched one way and billed the other.
        """
        return utils.is_given(self._model) and str(self._model).startswith("expression")

    @property
    def avatar_identity(self) -> str:
        # In local mode the avatar video is published by the local agent participant,
        # so the avatar identity is the local participant's identity.
        if self._mode == "local" and self._room is not None:
            return self._room.local_participant.identity
        return self._avatar_participant_identity

    @property
    def provider(self) -> str:
        return "bithuman"

    async def start(
        self,
        agent_session: AgentSession,
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_key: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_secret: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        await super().start(agent_session, room)
        if self._mode == "local":
            await self._start_local(agent_session, room)
        elif self._mode == "cloud":
            await self._start_cloud(
                agent_session,
                room,
                livekit_url=livekit_url,
                livekit_api_key=livekit_api_key,
                livekit_api_secret=livekit_api_secret,
            )
        else:
            raise BitHumanException(f"Invalid mode: {self._mode}")

    async def _start_local(self, agent_session: AgentSession, room: rtc.Room) -> None:
        from bithuman import AsyncBithuman

        if self._runtime:
            runtime = self._runtime
            logger.debug(
                "recorded previous bitHuman transaction",
                extra={"transaction_id": runtime.transaction_id},
            )
            runtime._regenerate_transaction_id()
            logger.debug(
                "started new bitHuman transaction", extra={"transaction_id": runtime.transaction_id}
            )
            await runtime._initialize_token()
        else:
            runtime = await AsyncBithuman.create(
                model_path=self._model_path,
                api_secret=self._api_secret,
                token=self._api_token,
                api_url=self._api_url,
            )
            self._runtime = runtime

        video_generator = BithumanGenerator(runtime)

        output_width, output_height = video_generator.video_resolution
        avatar_options = AvatarOptions(
            video_width=output_width,
            video_height=output_height,
            video_fps=video_generator.video_fps,
            audio_sample_rate=video_generator.audio_sample_rate,
            audio_channels=1,
        )

        audio_buffer = QueueAudioOutput(
            sample_rate=runtime.settings.INPUT_SAMPLE_RATE,
            wait_playback_start=True,
        )
        # create avatar runner
        self._avatar_runner = AvatarRunner(
            room=room,
            video_gen=video_generator,
            audio_recv=audio_buffer,
            options=avatar_options,
        )
        runner = self._avatar_runner
        video_generator.follow_audio(lambda: runner.audio_queued_duration)
        await self._avatar_runner.start()

        agent_session.output.replace_audio_tail(audio_buffer)

    async def _start_cloud(
        self,
        agent_session: AgentSession,
        room: rtc.Room,
        *,
        livekit_url: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_key: NotGivenOr[str] = NOT_GIVEN,
        livekit_api_secret: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        livekit_url = livekit_url or (os.getenv("LIVEKIT_URL") or NOT_GIVEN)
        livekit_api_key = livekit_api_key or (os.getenv("LIVEKIT_API_KEY") or NOT_GIVEN)
        livekit_api_secret = livekit_api_secret or (os.getenv("LIVEKIT_API_SECRET") or NOT_GIVEN)
        if not livekit_url:
            raise BitHumanException("livekit_url must be set by arguments or environment variables")

        job_ctx = get_job_context()
        local_participant_identity = job_ctx.local_participant_identity

        # Prepare attributes for JWT token
        attributes: dict[str, str] = {
            ATTRIBUTE_PUBLISH_ON_BEHALF: local_participant_identity,
        }

        # Only add api_secret if it's not None
        if self._api_secret is not None:
            attributes["api_secret"] = self._api_secret

        # Only add agent_id if it's actually provided (not NotGiven)
        if utils.is_given(self._avatar_id):
            attributes["agent_id"] = self._avatar_id

        # Only add image if it's actually provided (not NotGiven)
        # if utils.is_given(self._avatar_image) and self._avatar_image is not None:
        #     attributes["image"] = self._avatar_image

        livekit_token = await job_ctx.create_participant_token(
            kind="agent",
            identity=self._avatar_participant_identity,
            name=self._avatar_participant_name,
            grants=api.VideoGrants(room_join=True, room=room.name),
            # allow the avatar agent to publish audio and video on behalf of your local agent
            attributes=attributes,
            api_key=livekit_api_key or None,
            api_secret=livekit_api_secret or None,
        )

        logger.debug("starting avatar session")
        await self._start_cloud_agent(livekit_url, livekit_token, room.name)

        agent_session.output.replace_audio_tail(
            DataStreamAudioOutput(
                room=room,
                destination_identity=self._avatar_participant_identity,
                wait_playback_start=False,
            ),
        )

    async def _start_cloud_agent(
        self, livekit_url: str, livekit_token: str, room_name: str
    ) -> None:
        assert self._api_url is not None, "api_url is not set"

        # Determine if using custom API endpoint (not the default BitHuman auth API)
        # Custom endpoints use multipart/form-data format for direct avatar worker requests
        is_custom_endpoint = not self._is_default_api_url()

        if is_custom_endpoint and self._is_expression_model:
            # Use FormData format for custom endpoints
            # Parse async parameter from URL if present
            async_mode = self._parse_async_parameter_from_url()
            await self._send_formdata_request(
                livekit_url, livekit_token, room_name, async_mode=async_mode
            )
        else:
            # Default BitHuman API requires api_secret
            assert self._api_secret is not None, "api_secret is not set"
            # Use JSON format for default BitHuman API
            await self._send_json_request(livekit_url, livekit_token, room_name)

    def _is_default_api_url(self) -> bool:
        """
        Check if using the default BitHuman API URL.

        Returns:
            True if using default auth.api.bithuman.ai endpoint, False otherwise.
        """
        if self._api_url is None:
            return True
        try:
            parsed = urlparse(self._api_url)
            hostname = parsed.hostname
            if hostname is None:
                return False
            default_domains = ["auth.api.bithuman.ai", "api.bithuman.ai"]
            return hostname in default_domains
        except Exception:
            # If parsing fails, fallback to substring matching
            default_domains = ["auth.api.bithuman.ai", "api.bithuman.ai"]
            return any(domain in self._api_url for domain in default_domains)

    async def _send_json_request(
        self, livekit_url: str, livekit_token: str, room_name: str
    ) -> None:
        """
        Send request using JSON format (for default BitHuman API).

        Args:
            livekit_url: LiveKit server URL
            livekit_token: JWT token for room access
            room_name: Name of the LiveKit room
        """
        # Prepare JSON data.
        #
        # `model` names the avatar model for this session explicitly. Without it the
        # server falls back to `mode`, which can only distinguish the two
        # first-generation engines — so which model a second-generation avatar was
        # served as depended on a server-side default rather than on what the caller
        # asked for. `mode` is still sent, unchanged, for servers that predate `model`.
        json_data = {
            "livekit_url": livekit_url,
            "livekit_token": livekit_token,
            "room_name": room_name,
            "mode": "gpu"
            if (utils.is_given(self._avatar_image) and self._avatar_image is not None)
            or self._is_expression_model
            else "cpu",
        }
        if utils.is_given(self._model):
            json_data["model"] = str(self._model)

        # Handle avatar image - convert to base64 for JSON serialization
        if isinstance(self._avatar_image, Image.Image):
            img_byte_arr = io.BytesIO()
            self._avatar_image.save(img_byte_arr, format="JPEG", quality=95)
            img_byte_arr.seek(0)
            json_data["image"] = base64.b64encode(img_byte_arr.getvalue()).decode("utf-8")
        elif isinstance(self._avatar_image, str):
            json_data["image"] = self._avatar_image

        if utils.is_given(self._avatar_id):
            json_data["agent_id"] = self._avatar_id

        assert self._api_secret is not None, "api_secret is required for default API"

        headers = {
            "Content-Type": "application/json",
            "api-secret": self._api_secret,
        }

        await self._send_request_with_retry(
            headers=headers,
            json_data=json_data,
            form_data=None,
        )

    def _parse_async_parameter_from_url(self) -> bool | None:
        """
        Parse async parameter from api_url if present.

        Returns:
            True if async=true, False if async=false, None if not present
        """
        if self._api_url is None:
            return None

        try:
            parsed = urlparse(self._api_url)
            query_params = parse_qs(parsed.query)

            if "async" in query_params:
                async_value = query_params["async"][0].lower()
                if async_value == "true":
                    return True
                elif async_value == "false":
                    return False
        except Exception:
            # If parsing fails, return None (don't add async_mode parameter)
            pass

        return None

    async def _send_formdata_request(
        self, livekit_url: str, livekit_token: str, room_name: str, async_mode: bool | None = None
    ) -> None:
        """
        Send request using multipart/form-data format (for custom avatar worker endpoints).

        This format is used for direct communication with avatar workers like:
        - gpu-avatar-worker (FLOAT model)
        - cpu-avatar-worker
        - Cerebrium deployments

        Args:
            livekit_url: LiveKit server URL
            livekit_token: JWT token for room access
            room_name: Name of the LiveKit room
            async_mode: Optional async_mode parameter (parsed from URL if async parameter present)
        """
        # Build form data with required fields
        form_data = aiohttp.FormData()
        form_data.add_field("livekit_url", livekit_url)
        form_data.add_field("livekit_token", livekit_token)
        form_data.add_field("room_name", room_name)
        # Name the model here too, for the same reason the JSON request does: this
        # is the SELF-HOSTED path, and without it a worker cannot tell
        # `expression` from `expression-2` — the two render differently and meter
        # on different lines. Workers that predate the field ignore it (they read
        # the form into a dict and pick the keys they know), so sending it is
        # additive for every existing deployment.
        if utils.is_given(self._model):
            form_data.add_field("model", str(self._model))

        # Add async_mode parameter if parsed from URL
        # FastAPI Form bool accepts "true"/"false" strings and converts them to boolean
        if async_mode is not None:
            form_data.add_field("async_mode", "true" if async_mode else "false")

        # Handle avatar image - send as file upload or URL
        if isinstance(self._avatar_image, Image.Image):
            # Convert PIL Image to bytes and upload as file
            img_byte_arr = io.BytesIO()
            self._avatar_image.save(img_byte_arr, format="JPEG", quality=95)
            img_byte_arr.seek(0)
            form_data.add_field(
                "avatar_image",
                img_byte_arr,
                filename="avatar.jpg",
                content_type="image/jpeg",
            )
        elif isinstance(self._avatar_image, str):
            # String can be URL or base64 - check if it's a URL
            if self._avatar_image.startswith(("http://", "https://")):
                form_data.add_field("avatar_image_url", self._avatar_image)
            elif _is_valid_base64(self._avatar_image):
                # Valid base64 string, decode and upload as file
                try:
                    decoded_image = base64.b64decode(self._avatar_image)
                    img_byte_arr = io.BytesIO(decoded_image)
                    form_data.add_field(
                        "avatar_image",
                        img_byte_arr,
                        filename="avatar.jpg",
                        content_type="image/jpeg",
                    )
                except Exception as err:
                    # If decode fails despite validation, raise error
                    raise BitHumanException(
                        f"Failed to decode base64 avatar image: {self._avatar_image[:50]}..."
                    ) from err
            else:
                # Not a URL and not valid base64, raise error
                raise BitHumanException(
                    f"Invalid avatar image string: must be a URL (starting with http:// or https://) "
                    f"or valid base64 encoded data. Got: {self._avatar_image[:50]}..."
                )

        # Add avatar_id if provided
        if utils.is_given(self._avatar_id):
            form_data.add_field("avatar_id", self._avatar_id)

        # Authorization header for custom endpoints uses api_token (Bearer token format)
        # Note: api_token is different from api_secret - token is for direct API access,
        # while secret is for BitHuman's authentication service
        auth_token = self._api_token or self._api_secret
        if auth_token is None:
            raise BitHumanException(
                "api_token or api_secret is required for custom endpoint requests. "
                "Set BITHUMAN_API_TOKEN or BITHUMAN_API_SECRET environment variable."
            )

        headers = {
            "Authorization": f"Bearer {auth_token}",
        }

        await self._send_request_with_retry(
            headers=headers,
            json_data=None,
            form_data=form_data,
        )

    async def _send_request_with_retry(
        self,
        headers: dict[str, str],
        json_data: dict | None = None,
        form_data: aiohttp.FormData | None = None,
    ) -> None:
        """
        Send HTTP request with retry logic.

        Handles both JSON and FormData request formats with configurable retry behavior.

        Args:
            headers: HTTP headers to include in the request
            json_data: JSON payload (mutually exclusive with form_data)
            form_data: FormData payload (mutually exclusive with json_data)

        Raises:
            APIStatusError: If bitHuman returns a non-retryable error, or a retryable one
                persists after all retries
            APIConnectionError: If all retry attempts fail
        """
        for attempt in range(self._conn_options.max_retry + 1):
            try:
                async with self._ensure_http_session().post(
                    self._api_url,
                    headers=headers,
                    json=json_data,
                    data=form_data,
                    timeout=aiohttp.ClientTimeout(sock_connect=self._conn_options.timeout),
                ) as response:
                    if not response.ok:
                        text = await response.text()
                        raise APIStatusError(
                            "Server returned an error", status_code=response.status, body=text
                        )
                    return

            except APIStatusError as e:
                # A 4xx such as a bad API secret will fail the same way every time.
                if not e.retryable:
                    raise
                logger.warning(
                    "failed to call bithuman avatar api",
                    extra={
                        "error_message": e.message,
                        "retryable": e.retryable,
                        "attempt": attempt + 1,
                        "status_code": e.status_code,
                    },
                )
                if attempt >= self._conn_options.max_retry:
                    raise
                await asyncio.sleep(self._conn_options.retry_interval)
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                logger.warning(
                    "failed to call bithuman avatar api",
                    extra={
                        "attempt": attempt + 1,
                        ATTR_LK_ERROR: str(e),
                        ATTR_ERROR_TYPE: type(e).__name__,
                    },
                )
                if attempt >= self._conn_options.max_retry:
                    raise APIConnectionError(
                        "Failed to start Bithuman Avatar Session after all retries"
                    ) from e
                await asyncio.sleep(self._conn_options.retry_interval)

        raise APIConnectionError("Failed to start Bithuman Avatar Session after all retries")

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None:
            self._http_session = utils.http_context.http_session()

        return self._http_session

    @property
    def runtime(self) -> AsyncBithuman:
        if self._runtime is None:
            raise BitHumanException("Runtime not initialized")
        return self._runtime

    async def aclose(self) -> None:
        await super().aclose()
        if self._mode == "local" and self._runtime is not None:
            self._runtime.cleanup()


# A picture goes out through the synchronizer's video pacer, which can hold it for up
# to one frame interval; releasing it this much before its audio starts playing
# lands its capture on the audio's playout on average (measured on Essence 2 at
# 25 fps and Expression 2 at 20 fps).
_PICTURE_LEAD_S = 0.025


class BithumanGenerator(VideoGenerator):
    def __init__(self, runtime: AsyncBithuman):
        self._runtime = runtime
        self._audio_queued: Callable[[], float] | None = None
        self._pending: deque[tuple[float, rtc.VideoFrame]] = deque()

    def follow_audio(self, audio_queued: Callable[[], float] | None) -> None:
        """Release each picture when the audio pushed with it starts playing out.

        ``audio_queued`` returns the seconds of audio already pushed to the room
        and not yet played (``AvatarRunner.audio_queued_duration``). Without it a
        picture is published as soon as it is rendered while its audio waits
        behind everything the audio source still holds, so the mouth leads the
        voice by that queue (~100 ms once the source has filled).
        """
        self._audio_queued = audio_queued

    @property
    def video_resolution(self) -> tuple[int, int]:
        frame = self._runtime.get_first_frame()
        if frame is None:
            raise ValueError("Failed to read frame")
        return frame.shape[1], frame.shape[0]

    @property
    def video_fps(self) -> int:
        return self._runtime.settings.FPS

    @property
    def audio_sample_rate(self) -> int:
        return self._runtime.settings.INPUT_SAMPLE_RATE

    @utils.log_exceptions(logger=logger)
    async def push_audio(self, frame: rtc.AudioFrame | AudioSegmentEnd) -> None:
        if isinstance(frame, AudioSegmentEnd):
            await self._runtime.flush()
            return
        await self._runtime.push_audio(bytes(frame.data), frame.sample_rate, last_chunk=False)

    def clear_buffer(self) -> None:
        # the audio these pictures belong to is being cleared too
        self._pending.clear()
        self._runtime.interrupt()

    def __aiter__(self) -> AsyncIterator[rtc.VideoFrame | rtc.AudioFrame | AudioSegmentEnd]:
        return self._stream_impl()

    async def _stream_impl(
        self,
    ) -> AsyncGenerator[rtc.VideoFrame | rtc.AudioFrame | AudioSegmentEnd, None]:
        def create_video_frame(image: np.ndarray) -> rtc.VideoFrame:
            image = np.ascontiguousarray(image[:, :, ::-1])  # BGR -> RGB
            return rtc.VideoFrame(
                width=image.shape[1],
                height=image.shape[0],
                type=rtc.VideoBufferType.RGB24,
                data=image.tobytes(),
            )

        def create_audio_frame(audio_chunk: Any) -> rtc.AudioFrame:
            return rtc.AudioFrame(
                data=audio_chunk.bytes,
                sample_rate=audio_chunk.sample_rate,
                num_channels=1,
                samples_per_channel=len(audio_chunk.array),
            )

        frames = self._runtime.run().__aiter__()
        next_frame: asyncio.Future[Any] | None = None
        try:
            while True:
                if self._audio_queued is None and not self._pending:
                    try:
                        frame = await frames.__anext__()
                    except StopAsyncIteration:
                        return
                else:
                    # wait for the next frame or the next picture's release, whichever
                    # comes first, so a picture is never held back until a frame arrives
                    if next_frame is None:
                        next_frame = asyncio.ensure_future(frames.__anext__())
                    timeout = (
                        max(0.0, self._pending[0][0] - time.monotonic()) if self._pending else None
                    )
                    done, _ = await asyncio.wait({next_frame}, timeout=timeout)
                    while self._pending and self._pending[0][0] <= time.monotonic():
                        yield self._pending.popleft()[1]
                    if not done:
                        continue
                    try:
                        frame = next_frame.result()
                    except StopAsyncIteration:
                        while self._pending:  # the last pictures, each still on time
                            release, picture = self._pending.popleft()
                            await asyncio.sleep(max(0.0, release - time.monotonic()))
                            yield picture
                        return
                    finally:
                        next_frame = None

                audio_chunk = frame.audio_chunk
                if (
                    self._audio_queued is not None
                    and frame.bgr_image is not None
                    and audio_chunk is not None
                ):
                    # the audio first; its picture when that audio starts playing out
                    yield create_audio_frame(audio_chunk)
                    try:
                        queued = max(0.0, float(self._audio_queued()))
                    except Exception:
                        queued = 0.0
                    duration = len(audio_chunk.array) / audio_chunk.sample_rate
                    release = time.monotonic() + max(0.0, queued - duration) - _PICTURE_LEAD_S
                    self._pending.append((release, create_video_frame(frame.bgr_image)))
                else:
                    if frame.bgr_image is not None:
                        yield create_video_frame(frame.bgr_image)
                    if audio_chunk is not None:
                        yield create_audio_frame(audio_chunk)

                if frame.end_of_speech:
                    yield AudioSegmentEnd()
        finally:
            if next_frame is not None:
                next_frame.cancel()

    async def stop(self) -> None:
        await self._runtime.stop()
