"""Configure the forkserver before importing livekit.agents, which imports NumPy."""

import os

# OpenBLAS otherwise starts a native thread pool at import, making the fork unsafe.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
