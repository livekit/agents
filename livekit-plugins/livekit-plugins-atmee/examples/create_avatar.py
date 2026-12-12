"""Create an Atmee avatar from a portrait (and, for v2, a voice sample).

Env: ATMEE_API_KEY (with the ``avatars:write`` scope).

Run from the repository root:
    uv run python livekit-plugins/livekit-plugins-atmee/examples/create_avatar.py \\
        --name Val --image val.png
    uv run python livekit-plugins/livekit-plugins-atmee/examples/create_avatar.py \\
        --name Val --image val.png --voice val.mp3 --engine v2

Files may also be https:// URLs. Prints the ``ATMEE_AVATAR_ID`` to render it with, for example
in the Atmee persona of ``examples/avatar``.
"""

import argparse
import asyncio
import time

from dotenv import load_dotenv

from livekit.plugins import atmee

load_dotenv()


async def main() -> None:
    parser = argparse.ArgumentParser(description="Create an Atmee avatar.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--image", required=True, help="portrait: a file or an https:// URL")
    parser.add_argument("--voice", help="voice sample, 10 to 60 s (required for v2)")
    parser.add_argument("--engine", choices=["v1", "v2", "v2hd"], default="v1")
    args = parser.parse_args()

    async with atmee.AtmeeAPI() as client:
        started = time.monotonic()
        avatar_id = await client.create_avatar(
            args.name, args.image, voice=args.voice, engine=args.engine
        )
        print(f"created {avatar_id}; waiting until it is ready...")
        # raises AtmeeException if the build fails or needs attention in the studio
        info = await client.wait_until_ready(avatar_id)
        print(
            f"ready in {time.monotonic() - started:.0f} s: {info.name} "
            f"({info.engine}, {info.kind})\n\nATMEE_AVATAR_ID={avatar_id}"
        )


if __name__ == "__main__":
    asyncio.run(main())
