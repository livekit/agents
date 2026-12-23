from __future__ import annotations

import gc
import os
import threading

from .. import _core
from . import _FORKSERVER_PRELOAD_MODULES, load_preload_modules

load_preload_modules(
    [
        "livekit.agents.ipc._preload",
        *filter(None, os.environ[_FORKSERVER_PRELOAD_MODULES].split(os.pathsep)),
    ]
)


def _native_threads() -> list[str]:
    # Native threads by name on Linux; elsewhere only their count is known.
    try:
        tasks = os.listdir("/proc/self/task")
    except OSError:
        try:
            import psutil

            return ["thread"] * psutil.Process().num_threads()
        except Exception as error:
            raise RuntimeError("cannot inspect forkserver threads; refusing to fork") from error
    names = []
    for tid in tasks:
        try:
            with open(f"/proc/self/task/{tid}/comm") as f:
                names.append(f.read().strip())
        except OSError:
            names.append(tid)
    return names


# Forking with live threads is unsafe. Collect first: finalizers can start threads.
gc.collect()
_threads = _native_threads()
if not _threads:
    raise RuntimeError("cannot inspect forkserver threads; refusing to fork")
if threading.active_count() > 1 or len(_threads) > 1:
    raise RuntimeError(
        "forkserver preloads left background threads; refusing to fork: "
        f"Python threads {[t.name for t in threading.enumerate()]}, OS threads {_threads}"
    )

# Unpickling the job can construct native storage before job_main runs.
_forkserver_pid = os.getpid()


def _init_child() -> None:
    if os.getppid() == _forkserver_pid:
        _core.init(_core.Role.Job)


os.register_at_fork(after_in_child=_init_child)
gc.freeze()
