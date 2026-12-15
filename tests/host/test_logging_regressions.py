"""Logging preserves user fields and Unicode without dumping local credentials."""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

import pytest

from livekit.agents import cli
from livekit.agents.version import __version__


@pytest.mark.parametrize("style", ["json", "dev", "console"])
def test_exception_tracebacks_exclude_local_credentials(
    style: Literal["json", "dev", "console"], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tracebacks omit local credentials; https://github.com/livekit/agents/pull/5300."""
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdout", output)
    handler = cli.setup_logging("debug", style)
    logger = logging.getLogger("customer.failure")
    api_key = "key-must-never-appear"
    api_secret = "secret-must-never-appear"
    try:
        try:
            raise RuntimeError("application failed")
        except RuntimeError:
            logger.exception("could not start")
        line = output.getvalue()
        assert "application failed" in line and "RuntimeError" in line
        assert api_key not in line and api_secret not in line
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def test_logging_keeps_scope_user_fields_and_style_without_changing_record_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Logging preserves user fields and rendering; https://github.com/livekit/agents/pull/4040 https://github.com/livekit/agents/pull/4142 https://github.com/livekit/agents/pull/4146 https://github.com/livekit/agents/pull/4169."""
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setenv("LIVEKIT_REGION_NAME", "cloud-region")
    factory = logging.getLogRecordFactory()
    handler = cli.setup_logging("info", "json")
    try:
        logging.getLogger("customer.scope").info(
            "hello %s", "Ada", extra={"region": "user-region", "scope": "custom", "request": 17}
        )
        record = json.loads(output.getvalue())
        assert record["message"] == "hello Ada"
        assert record["name"] == "customer.scope"
        assert record["region"] == "user-region"
        assert record["scope"] == "custom" and record["request"] == 17
        assert logging.getLogRecordFactory() is factory
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def test_stdout_reserves_conversation_fields_but_keeps_os_thread_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdout", output)
    handler = cli.setup_logging("info", "json")
    reserved = {"lk.thread_id", "lk.channel"}
    try:
        logging.getLogger("customer.startup").info(
            "starting", extra={"thread_id": 42, **dict.fromkeys(reserved, "stale")}
        )
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()

    record = json.loads(output.getvalue())
    assert record["thread_id"] == 42
    assert reserved.isdisjoint(record)


@pytest.mark.parametrize("value", ["hosted", "", None])
def test_log_version_fields_before_job_start(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdout", output)
    from livekit.agents import telemetry

    monkeypatch.setattr(telemetry, "_fields", None)
    monkeypatch.delenv("LIVEKIT_DEPLOYED_AGENT_VERSION", raising=False)
    for name, suffix in [("LIVEKIT_AGENT_VERSION", "v2"), ("LIVEKIT_AGENT_DEPLOYMENT", "blue")]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, f"{value}-{suffix}" if value else "")

    handler = cli.setup_logging("info", "json")
    try:
        logger = logging.getLogger("customer.startup")
        monkeypatch.setenv("LIVEKIT_AGENT_VERSION", "changed")
        telemetry._install()
        assert telemetry._process_fields().log_fields.get("lk.agent_version") == (
            f"{value}-v2" if value else None
        )
        logger.info("starting")
        custom = {
            "lk.agent_version": "custom",
            "lk.deployment_id": "test",
            "lk.sdk.version": "override",
        }
        logger.info("ready", extra=custom)
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()

    default, explicit = [json.loads(line) for line in output.getvalue().splitlines()]
    assert {"sdk_version", "agent_version", "agent_deployment"}.isdisjoint(default)
    assert default["lk.sdk.version"] == __version__
    assert "lk.thread_id" not in default and "thread_id" not in default
    if value:
        assert default["lk.agent_version"] == "hosted-v2"
        assert default["lk.deployment_id"] == "hosted-blue"
    else:
        assert "lk.agent_version" not in default
        assert "lk.deployment_id" not in default
    assert custom.items() <= explicit.items()


def test_deployed_version_takes_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit.agents import telemetry

    monkeypatch.setattr(telemetry, "_fields", None)
    monkeypatch.setenv("LIVEKIT_DEPLOYED_AGENT_VERSION", "deployed")
    monkeypatch.setenv("LIVEKIT_AGENT_VERSION", "local")
    assert telemetry._process_fields().log_fields.get("lk.agent_version") == "deployed"


class _Customer:
    def __str__(self) -> str:
        return "customer #42"


def test_a_json_log_field_json_cannot_hold_is_written_as_its_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A log field that is not JSON (an application object) is written as its `str()`, and the
    line is still logged."""
    output = io.StringIO()
    monkeypatch.setattr(sys, "stdout", output)
    handler = cli.setup_logging("info", "json")
    try:
        logging.getLogger("customer.fields").info("served", extra={"lk.pii.customer": _Customer()})
        record = json.loads(output.getvalue())
        assert record["message"] == "served"
        assert record["lk.pii.customer"] == "customer #42"
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


@pytest.mark.parametrize("style", ["json", "dev", "console"])
def test_cp1252_console_keeps_unicode_messages_and_exception_text(
    style: Literal["json", "dev", "console"], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy consoles preserve Unicode logs; https://github.com/livekit/agents/pull/7594."""
    buffer = io.BytesIO()
    output = io.TextIOWrapper(buffer, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", output)
    handler = cli.setup_logging("info", style)
    words = "hello 日本語 🦀"
    try:
        try:
            raise ValueError(words)
        except ValueError:
            logging.getLogger("customer.unicode").exception(words)
        output.flush()
        line = buffer.getvalue().decode("cp1252")
        if style == "json":
            record = json.loads(line)
            assert record["message"] == words
            assert words in record["exception"]
        else:
            assert words.encode("cp1252", "backslashreplace").decode("cp1252") in line
            assert "ValueError" in line
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
        output.detach()


@pytest.mark.parametrize("redact", [True, False])
def test_hosted_job_holds_early_records_and_filters_its_own_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, redact: bool
) -> None:
    from livekit.agents import _hosted_logs as hosted

    monkeypatch.setenv("LIVEKIT_HOSTED_LOGS", "true")
    monkeypatch.setenv("LIVEKIT_HOSTED_LOGS_JOBS_DIR", str(tmp_path))
    monkeypatch.setattr(hosted, "_handed_off", True)
    output = hosted.thread_job_output("AJ_test", {"job_id": "AJ_test"}, redaction=False)
    assert output is not None
    router = hosted._ThreadJobRouter()
    router.setFormatter(cli._LogFormatter("json", ensure_ascii=False))
    token = hosted.current_job_output.set(output)
    try:
        try:
            raise ValueError("private message")
        except ValueError:
            record = logging.makeLogRecord(
                {
                    "msg": "request failed",
                    "name": "customer",
                    "levelname": "ERROR",
                    "exc_info": sys.exc_info(),
                    "status_code": 429,
                    "nested": {"lk.pii.input": "private text"},
                }
            )
        router.handle(record)
        assert not (tmp_path / "job-AJ_test.log").read_bytes()
        output.decide(logs=True, redaction=redact)
        output.decide(logs=False, redaction=not redact)
    finally:
        hosted.current_job_output.reset(token)
        output.close()
        router.close()
    line = (tmp_path / "job-AJ_test.export.done.log").read_text()
    assert ("private message" in line) != redact
    assert ("private text" in line) != redact
    assert json.loads(line)["status_code"] == 429
    assert record.exc_info is not None


@pytest.mark.parametrize("available", [True, False])
def test_only_successful_hosted_handoff_disables_cloud_log_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, available: bool
) -> None:
    from livekit.agents import _hosted_logs as hosted

    monkeypatch.setattr(hosted, "_handed_off", False)
    monkeypatch.setenv("LIVEKIT_HOSTED_LOGS", "true")
    monkeypatch.delenv("LIVEKIT_HOSTED_LOGS_HANDED_OFF", raising=False)
    jobs = tmp_path / "jobs"
    if not available:
        jobs.touch()
    monkeypatch.setenv("LIVEKIT_HOSTED_LOGS_JOBS_DIR", str(jobs))
    handoff = tmp_path / "handoff"
    monkeypatch.setenv("LIVEKIT_HOSTED_LOGS_HANDOFF_FILE", str(handoff))
    hosted.hand_off()
    assert hosted.logs_handed_off() == available
    assert handoff.exists() == available
    assert (os.environ.pop("LIVEKIT_HOSTED_LOGS_HANDED_OFF", None) == "1") == available


def test_hosted_process_switches_files_without_exporting_private_intervals(tmp_path: Path) -> None:
    # Exercise the actual stdout and stderr descriptors outside the pytest process.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from livekit.agents import _hosted_logs as hosted

path = hosted._new_job_file(sys.argv[1], "AJ_test")
assert hosted._dup_onto_std(path)
output = hosted._ProcessOutput(path, "AJ_test", {}, redaction=False)
output.decide(logs=False, redaction=False)
print("before")
output.update_logs(True)
print("first")
output.update_logs(False)
print("private", file=sys.stderr)
output.update_logs(True)
print("second", file=sys.stderr)
""",
            str(tmp_path),
        ],
        check=True,
    )
    assert (tmp_path / "job-AJ_test.export.log").read_text().splitlines() == ["first", "second"]
    assert (tmp_path / "job-AJ_test.private.log").read_text().splitlines() == ["before", "private"]
