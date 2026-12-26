"""The application selects its storage before cli.run_app starts the worker."""

from pathlib import Path

import pytest

from livekit.agents import __main__ as launcher


@pytest.mark.parametrize(
    ("command", "options", "expected"),
    [
        ("start", [], False),
        ("start", ["--dev"], True),
        ("console", ["--connect-addr=localhost:9"], True),
    ],
)
def test_dev_mode_at_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    options: list[str],
    expected: bool,
) -> None:
    monkeypatch.setenv("LIVEKIT_DEV_MODE", "0")
    entrypoint = tmp_path / "main.py"
    entrypoint.write_text(
        f"from livekit.agents.utils import is_dev_mode\nassert is_dev_mode() is {expected}\n"
    )
    assert launcher.main([command, str(entrypoint), *options]) == 0
