"""Tests for the optional, lazily imported Murf BVC exports of livekit.plugins.murf."""

from __future__ import annotations

import sys
import types

import pytest

from livekit.plugins import murf

pytestmark = pytest.mark.unit

BVC_MODULE = "livekit.plugins.murf_bvc"


@pytest.fixture(autouse=True)
def _clear_cached_bvc_exports(monkeypatch: pytest.MonkeyPatch) -> None:
    # __getattr__ caches resolved exports in the module globals; start each test without them.
    for name in ("BVC", "prewarm_bvc"):
        monkeypatch.delitem(vars(murf), name, raising=False)


def test_importing_murf_does_not_import_bvc() -> None:
    # Nothing in the test suite imports the real BVC package, so if it is loaded here,
    # importing murf (or using murf.TTS) pulled it in.
    assert murf.TTS is not None
    assert BVC_MODULE not in sys.modules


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


def test_missing_bvc_package_gives_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, BVC_MODULE, None)  # makes the import fail

    with pytest.raises(ImportError, match=r"livekit-plugins-murf\[bvc\]"):
        murf.BVC  # noqa: B018

    with pytest.raises(ImportError, match=r"livekit-plugins-murf\[bvc\]"):
        murf.prewarm_bvc  # noqa: B018


def test_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError):
        murf.does_not_exist  # type: ignore[attr-defined]  # noqa: B018
