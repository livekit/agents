"""Run as ``-m``: a forkserver job process reports the freeze count it inherited and whether its
own garbage collector still frees a cycle."""

from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
import weakref
from multiprocessing.connection import Connection

from livekit.agents.ipc import configure_forkserver
from livekit.agents.storage import SQLiteStorage


class _Cycle:
    reference: _Cycle


def _inspect_gc(connection: Connection, storage: SQLiteStorage) -> None:
    freeze_count = gc.get_freeze_count()

    cycle = _Cycle()
    cycle.reference = cycle
    cycle_reference = weakref.ref(cycle)
    del cycle
    gc.collect()

    connection.send(
        {
            "freeze_count": freeze_count,
            "child_storage": storage.holder.endswith(f"-{os.getpid()}"),
            "child_cycle_collected": cycle_reference() is None,
        }
    )
    connection.close()


if __name__ == "__main__":
    context = mp.get_context("forkserver")
    configure_forkserver(context, ())
    parent_connection, child_connection = context.Pipe(duplex=False)
    # Storage needs the child core while multiprocessing unpickles the arguments.
    process = context.Process(target=_inspect_gc, args=(child_connection, SQLiteStorage()))

    process.start()
    child_connection.close()
    outcome = parent_connection.recv()
    parent_connection.close()
    process.join()

    if process.exitcode != 0:
        raise SystemExit(process.exitcode)

    print(json.dumps(outcome))
