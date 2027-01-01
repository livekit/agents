"""Finalize the forkserver before it starts accepting jobs.

Cyclic GC in a job process writes inherited object metadata and makes those
pages private.
"""

import gc

from .proc_client import _protect_from_sigterm

# A service stop can signal the entire cgroup. Keep the forkserver alive to report
# child exit codes until multiprocessing closes its last client pipe.
_protect_from_sigterm()

# Do not freeze unreachable cycles for the forkserver lifetime.
gc.collect()
gc.freeze()
