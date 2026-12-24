from __future__ import annotations

import json
import multiprocessing as mp
import sys
from multiprocessing.connection import Connection

from livekit import rtc
from livekit.agents import Plugin
from livekit.plugins import murf


def _use_rtc(connection: Connection) -> None:
    outcome = {"bvc_preloaded": "livekit.plugins.murf_bvc" in sys.modules}
    try:
        rtc.AudioResampler(48000, 24000)
        # an offline key, so that no license is requested
        options = murf.BVC(license_key="invalid")
        outcome["native_filter"] = isinstance(options, rtc.NoiseCancellationOptions)
    except Exception as e:
        outcome["error"] = repr(e)

    connection.send(outcome)
    connection.close()


if __name__ == "__main__":
    context = mp.get_context("forkserver")
    # the same packages, in the same order, as AgentServer preloads
    context.set_forkserver_preload([p.package for p in Plugin.registered_plugins])
    parent_connection, child_connection = context.Pipe(duplex=False)
    process = context.Process(target=_use_rtc, args=(child_connection,))

    process.start()
    child_connection.close()
    outcome = parent_connection.recv()
    parent_connection.close()
    process.join()

    if process.exitcode != 0:
        raise SystemExit(process.exitcode)

    print(json.dumps(outcome))
