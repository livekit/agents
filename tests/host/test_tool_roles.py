"""Declared tool roles, and the hint the model gets when an identity lookup fails."""

from __future__ import annotations

from livekit.agents import Agent, RunContext, ToolError, VoiceSession, function_tool, llm
from livekit.agents.llm import FunctionCallOutput, ToolRole
from livekit.agents.llm.tool_context import IDENTITY_LOOKUP_HINT
from tests.fakes import FakeLLM, tool_call

_NO_MATCH = "No record matched."
_BY_USER_ID = "get_user_details(user_id=...)"


def _hint(*lookups: str) -> str:
    return IDENTITY_LOOKUP_HINT.format(tools=" or ".join(lookups))


def _outputs(items: list[llm.ChatItem]) -> list[FunctionCallOutput]:
    return [i for i in items if isinstance(i, FunctionCallOutput)]


def _account_agent(model: FakeLLM) -> Agent:
    """An agent with identity lookups by email, by user ID and by full name, and a read tool."""
    agent = Agent(instructions="Help the caller with their account.", llm=model)

    @agent.tool(role="identity")
    def find_user_id_by_email(ctx: RunContext, email: str) -> str:
        """Find a user by email."""
        raise ToolError(_NO_MATCH)

    @agent.tool(role="identity")
    def get_user_details(ctx: RunContext, user_id: str) -> str:
        """Get a user's details by user ID."""
        if user_id == "ann_17":
            return "Ann, 17 Main St"
        raise ToolError(_NO_MATCH)

    @agent.tool(role="identity")
    def find_user_id_by_name(ctx: RunContext, first_name: str, last_name: str) -> str:
        """Find a user by full name."""
        raise ToolError(_NO_MATCH)

    @agent.tool(role="read")
    def get_order(ctx: RunContext, order_id: str) -> str:
        """Get an order."""
        raise ToolError(_NO_MATCH)

    return agent


def test_tool_role_values() -> None:
    assert set(ToolRole.__args__) == {"identity", "read", "write", "handoff"}


def test_a_decorated_tool_keeps_its_declared_role() -> None:
    @function_tool(role="identity")
    def find_user(ctx: RunContext, email: str) -> str:
        """Find a user by email."""
        return "u1"

    @function_tool
    def plain(ctx: RunContext) -> str:
        """No role."""
        return ""

    assert find_user.info.role == "identity"
    assert plain.info.role is None


def test_a_raw_schema_tool_keeps_its_declared_role() -> None:
    schema = {
        "name": "lookup_account",
        "description": "Look up an account by number.",
        "parameters": {
            "type": "object",
            "properties": {"account_number": {"type": "string"}},
            "required": ["account_number"],
        },
    }

    @function_tool(raw_schema=schema, role="identity")
    def lookup_account(raw_arguments: dict[str, object]) -> str:
        return "found"

    @function_tool(raw_schema={**schema, "name": "no_role"})
    def no_role(raw_arguments: dict[str, object]) -> str:
        return "found"

    assert lookup_account.info.role == "identity"
    assert no_role.info.role is None


def test_agent_tool_keeps_its_declared_role() -> None:
    agent = Agent(instructions="Help.")

    @agent.tool(role="write")
    def cancel_order(ctx: RunContext, order_id: str) -> str:
        """Cancel an order."""
        return "cancelled"

    assert cancel_order.info.role == "write"


async def test_a_failed_identity_lookup_names_the_other_single_argument_identity_lookups() -> None:
    model = FakeLLM([tool_call("find_user_id_by_email", email="ann@example.com"), "done"])
    agent = _account_agent(model)

    result = await agent.run("I'm Ann, ann@example.com")

    [output] = _outputs(result.new_messages())
    assert output.is_error
    assert output.output == f"{_NO_MATCH} {_hint(_BY_USER_ID)}"
    assert "find_user_id_by_email(" not in output.output
    assert "get_order" not in output.output
    assert "find_user_id_by_name" not in output.output


async def test_a_raw_schema_identity_lookup_is_named_with_its_required_argument() -> None:
    model = FakeLLM([tool_call("find_user_id_by_email", email="ann@example.com"), "done"])
    agent = _account_agent(model)

    @agent.tool(
        raw_schema={
            "name": "lookup_account",
            "description": "Look up an account by number.",
            "parameters": {
                "type": "object",
                "properties": {"account_number": {"type": "string"}},
                "required": ["account_number"],
            },
        },
        role="identity",
    )
    def lookup_account(raw_arguments: dict[str, object]) -> str:
        raise ToolError(_NO_MATCH)

    result = await agent.run("I'm Ann, ann@example.com")

    [output] = _outputs(result.new_messages())
    assert output.output == (
        f"{_NO_MATCH} {_hint(_BY_USER_ID, 'lookup_account(account_number=...)')}"
    )


async def test_no_hint_when_no_other_identity_lookup_takes_one_argument() -> None:
    model = FakeLLM([tool_call("find_user_id_by_email", email="ann@example.com"), "done"])
    agent = Agent(instructions="Help.", llm=model)

    @agent.tool(role="identity")
    def find_user_id_by_email(ctx: RunContext, email: str) -> str:
        """Find a user by email."""
        raise ToolError(_NO_MATCH)

    @agent.tool(role="identity")
    def find_user_id_by_name(ctx: RunContext, first_name: str, last_name: str) -> str:
        """Find a user by full name."""
        raise ToolError(_NO_MATCH)

    result = await agent.run("I'm Ann, ann@example.com")

    [output] = _outputs(result.new_messages())
    assert output.output == _NO_MATCH


async def test_a_failed_tool_without_the_identity_role_gets_no_hint() -> None:
    model = FakeLLM([tool_call("get_order", order_id="W1"), "done"])
    agent = _account_agent(model)

    result = await agent.run("Where is order W1?")

    [output] = _outputs(result.new_messages())
    assert output.is_error and output.output == _NO_MATCH


async def test_a_successful_identity_lookup_gets_no_hint() -> None:
    model = FakeLLM([tool_call("get_user_details", user_id="ann_17"), "done"])
    agent = _account_agent(model)

    result = await agent.run("My user ID is ann_17")

    [output] = _outputs(result.new_messages())
    assert not output.is_error and output.output == "Ann, 17 Main St"


async def test_the_hint_is_given_once_per_run() -> None:
    model = FakeLLM(
        [
            tool_call("find_user_id_by_email", email="ann@example.com"),
            tool_call("find_user_id_by_email", email="ann@example.org"),
            "done",
        ]
    )
    agent = _account_agent(model)

    result = await agent.run("I'm Ann, ann@example.com")

    first, second = _outputs(result.new_messages())
    assert first.output == f"{_NO_MATCH} {_hint(_BY_USER_ID)}"
    assert second.output == _NO_MATCH


async def test_a_voice_session_gives_the_hint_once_per_session() -> None:
    model = FakeLLM(
        [
            tool_call("find_user_id_by_email", email="ann@example.com"),
            "Could you give your user ID?",
            tool_call("find_user_id_by_email", email="ann@example.org"),
            "Could you give your user ID?",
        ]
    )
    async with VoiceSession(llm=model, vad=None) as session:
        await session.start(_account_agent(model))
        await session.generate_reply(user_input="I'm Ann, ann@example.com")
        await session.wait_for_idle()
        await session.generate_reply(user_input="Try ann@example.org")
        await session.wait_for_idle()

    first, second = _outputs(session.history.items)
    assert first.output == f"{_NO_MATCH} {_hint(_BY_USER_ID)}"
    assert second.output == _NO_MATCH
