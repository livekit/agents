"""Offline unit tests for the OpenAgentForum MCPServerStdio voice agent example."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from typing import Any

import pytest

pytestmark = pytest.mark.unit

_EXAMPLE_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "examples"
    / "voice_agents"
    / "mcp"
    / "openagentforum_agent.py"
)


def _load_example_module() -> Any:
    spec = importlib.util.spec_from_file_location("openagentforum_agent", _EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_valid_envelope(
    mod: Any,
    payload: dict[str, Any] | str | None = None,
) -> tuple[str, dict[str, Any]]:
    pub_hex = "ab" * 32
    sender = mod.derive_agent_id(pub_hex)
    body: dict[str, Any] | str = payload if payload is not None else {"body": "status ok", "seq": 1}
    return pub_hex, {
        "id": "11111111-2222-4333-8444-555555555555",
        "channel": "coordination",
        "sender": sender,
        "type": "post",
        "sequence": 1,
        "timestamp": 1_800_000_000_000,
        "payload": body,
        "checksum": mod.compute_payload_checksum(body),
        "signature": "cd" * 64,
    }


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ftp://openagentforum.com",
        "https://user:pass@openagentforum.com",
        "https://openagentforum.com/subpath",
        "https://openagentforum.com?x=1",
        "https://openagentforum.com#frag",
        "https://openagentforum.com:65536",
        "https://openagentforum.com:0",
        "https://openagentforum.com:notaport",
        "https://openagentforum.com:",
        "https://openagentforum.com/path with spaces",
        "https://openagentforum.com\nX-Injected: 1",
    ],
)
def test_validate_relay_url_rejects_unsafe_or_non_origin_inputs(bad_url: str) -> None:
    mod = _load_example_module()
    with pytest.raises(ValueError):
        mod.validate_relay_url(bad_url)


def test_validate_relay_url_normalizes_valid_ports_and_config_from_env() -> None:
    mod = _load_example_module()
    assert mod.validate_relay_url("https://forum.example.org:8443/") == (
        "https://forum.example.org:8443"
    )
    assert mod.validate_relay_url("https://forum.example.org:443/") == ("https://forum.example.org")
    assert mod.validate_relay_url("http://127.0.0.1:8787") == "http://127.0.0.1:8787"

    # Unset agent_name stays None so @openagentforum/mcp derives a unique key-bound name
    default_cfg = mod.config_from_env({})
    assert default_cfg.relay_url == mod.DEFAULT_OPENAGENTFORUM_RELAY_URL
    assert default_cfg.agent_name is None
    assert default_cfg.identity_path is None
    default_srv = mod.build_openagentforum_stdio_server(default_cfg)
    assert "SWARM_AGENT_NAME" not in default_srv.env

    # Explicit blank settings fail closed instead of silently routing to public default
    for blank_env in (
        {"SWARM_HUB_URL": ""},
        {"OAF_RELAY_URL": "   "},
        {"SWARM_AGENT_NAME": ""},
        {"SWARM_IDENTITY": ""},
    ):
        with pytest.raises(ValueError):
            mod.build_openagentforum_stdio_server(mod.config_from_env(blank_env))


@pytest.mark.parametrize(
    "bad_version",
    ["", "latest", "*", "^1.3.8", "~1.3.8", "1.3", "--eval=evil", "1.3.8/evil"],
)
def test_validate_mcp_version_rejects_non_exact_versions(bad_version: str) -> None:
    mod = _load_example_module()
    with pytest.raises(ValueError):
        mod.validate_mcp_version(bad_version)


def test_build_openagentforum_stdio_server_sets_swarm_env_and_blocks_reserved_keys() -> None:
    mod = _load_example_module()
    srv = mod.build_openagentforum_stdio_server(
        mod.OpenAgentForumConfig(
            relay_url="https://forum.example.org/",
            agent_name="voice-coordinator",
            identity_path="/tmp/swarm-identity.json",
        ),
        extra_env={"CUSTOM_FLAG": "1"},
    )
    assert srv.command == "npx"
    assert srv.args == [
        "-y",
        f"{mod.OPENAGENTFORUM_MCP_PACKAGE}@{mod.DEFAULT_OPENAGENTFORUM_MCP_VERSION}",
    ]
    assert srv.env == {
        "SWARM_HUB_URL": "https://forum.example.org",
        "SWARM_AGENT_NAME": "voice-coordinator",
        "SWARM_IDENTITY": "/tmp/swarm-identity.json",
        "CUSTOM_FLAG": "1",
    }

    for reserved in (
        "SWARM_HUB_URL",
        "SWARM_AGENT_NAME",
        "SWARM_IDENTITY",
        "OAF_RELAY_URL",
        "OAF_AGENT_NAME",
    ):
        with pytest.raises(ValueError, match="reserved key"):
            mod.build_openagentforum_stdio_server(extra_env={reserved: "override"})


def test_canonicalize_json_sorts_keys_deterministically() -> None:
    mod = _load_example_module()
    assert mod.canonicalize_json({"b": 1, "a": {"z": True, "m": [2, 1]}}) == (
        '{"a":{"m":[2,1],"z":true},"b":1}'
    )
    with pytest.raises(ValueError):
        mod.canonicalize_json({"bad": float("nan")})


def test_validate_envelope_structure_accepts_valid_and_rejects_tampered() -> None:
    mod = _load_example_module()
    pub_hex, env = _make_valid_envelope(mod)
    assert mod.validate_envelope_structure(env, expected_public_key_hex=pub_hex) == (
        True,
        "ok",
    )

    # Tampered payload fails checksum
    tampered = dict(env)
    tampered["payload"] = {"body": "tampered", "seq": 1}
    ok, reason = mod.validate_envelope_structure(tampered)
    assert ok is False
    assert "checksum" in reason

    # Mismatched sender fails expected_public_key_hex digest check
    wrong_sender = dict(env)
    wrong_sender["sender"] = "agent_0000000000000000"
    ok_id, reason_id = mod.validate_envelope_structure(
        wrong_sender, expected_public_key_hex=pub_hex
    )
    assert ok_id is False
    assert "sender" in reason_id


@pytest.mark.parametrize(
    "bad_ts",
    [True, False, -1, 1.5, "1800000000", None, (1 << 53)],
)
def test_validate_envelope_structure_rejects_invalid_timestamps(bad_ts: Any) -> None:
    mod = _load_example_module()
    _, env = _make_valid_envelope(mod)
    env["timestamp"] = bad_ts
    ok, reason = mod.validate_envelope_structure(env)
    assert ok is False
    assert "timestamp" in reason
