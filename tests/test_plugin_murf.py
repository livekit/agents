"""Tests for the optional Murf BVC exports of livekit.plugins.murf."""

from __future__ import annotations

import importlib.util
import json
import multiprocessing as mp
import os
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from livekit.plugins import murf

pytestmark = pytest.mark.unit

BVC_MODULE = "livekit.plugins.murf_bvc"

requires_bvc = pytest.mark.skipif(
    importlib.util.find_spec(BVC_MODULE) is None, reason="the bvc extra is not installed"
)


@pytest.fixture
def without_bvc_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    # the state of the module when the bvc extra isn't installed
    for name in ("BVC", "prewarm_bvc"):
        monkeypatch.delitem(vars(murf), name, raising=False)


@requires_bvc
def test_bvc_exports_are_usable_from_a_job_thread() -> None:
    """Console mode runs the setup function on a job thread, where plugins can't register."""
    with ThreadPoolExecutor(max_workers=1) as executor:
        bvc, prewarm = executor.submit(lambda: (murf.BVC, murf.prewarm_bvc)).result()

    assert callable(bvc)
    assert callable(prewarm)


@requires_bvc
@pytest.mark.skipif(
    "forkserver" not in mp.get_all_start_methods(),
    reason="forkserver is not available on this platform",
)
def test_forked_jobs_can_use_rtc_after_bvc_is_preloaded() -> None:
    helper = Path(__file__).parent / "utils" / "murf_bvc_forkserver.py"
    result = subprocess.run(
        [sys.executable, str(helper)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
        # as in a fresh process: importing murf in this one has set the variable
        env={k: v for k, v in os.environ.items() if k != "MURF_BVC_NATIVE_FILTER"},
    )

    assert json.loads(result.stdout.splitlines()[-1]) == {
        "bvc_preloaded": True,
        "native_filter": True,
    }


@pytest.mark.usefixtures("without_bvc_exports")
def test_bvc_exports_resolve_from_bvc_package(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = types.ModuleType(BVC_MODULE)

    class FakeBVC:
        pass

    def fake_prewarm() -> bool:
        return True

    fake.BVC = FakeBVC  # type: ignore[attr-defined]
    fake.prewarm = fake_prewarm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, BVC_MODULE, fake)

    assert murf.BVC is FakeBVC
    assert murf.prewarm_bvc is fake_prewarm


@pytest.mark.usefixtures("without_bvc_exports")
def test_missing_bvc_package_gives_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, BVC_MODULE, None)  # makes the import fail

    with pytest.raises(ImportError, match=r"livekit-plugins-murf\[bvc\]"):
        murf.BVC  # noqa: B018

    with pytest.raises(ImportError, match=r"livekit-plugins-murf\[bvc\]"):
        murf.prewarm_bvc  # noqa: B018


def test_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError):
        murf.does_not_exist  # type: ignore[attr-defined]  # noqa: B018
