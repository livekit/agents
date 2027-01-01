import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from livekit.agents.voice.hydradb_memory import DurableFact, HydraDBMemory

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_bolt_contract_consent_and_scope():
    driver = MagicMock()
    session = AsyncMock()
    driver.session.return_value.__aenter__.return_value = session
    result = AsyncMock()
    session.run.return_value = result
    memory = HydraDBMemory(driver, graph_id="memory-test", cypher_engine="legacy")
    fact = DurableFact(200, "prefers", "email", "approved-1", int(time.time()) + 100)
    with pytest.raises(PermissionError):
        await memory.remember(100, fact, consent=False)
    session.run.assert_not_awaited()
    await memory.remember(100, fact, consent=True)
    query = session.run.call_args.args[0]
    assert "MERGE" in query and "$scope" in query
    assert "email" not in query
    assert session.run.call_args.kwargs["scope"] == 100
    assert session.run.call_args.kwargs["fact"] == 200
    result.consume.assert_awaited_once()
    result.data.return_value = [
        {
            "fact_id": 200,
            "relation": "prefers",
            "value": "email",
            "source_id": "approved-1",
            "expires_at": fact.expires_at,
        }
    ]
    assert await memory.recall(100, now=1) == (fact,)
    assert "f.expires_at > $now" in session.run.call_args.args[0]
    result.data.return_value = []
    assert await memory.recall(101, now=1) == ()
    assert session.run.call_args.kwargs["scope"] == 101
    await memory.forget(100, 200)
    assert "DETACH DELETE f" in session.run.call_args.args[0]
    assert session.run.call_args.kwargs == {"scope": 100, "fact": 200}
    driver.session.assert_called_with(database="memory-test")


@pytest.mark.parametrize("engine", ["datafusion", "experimental", "unknown", ""])
def test_hydradb_memory_rejects_unverified_engines(engine):
    driver = MagicMock()
    with pytest.raises(ValueError, match="legacy Cypher engine"):
        HydraDBMemory(driver, graph_id="memory-test", cypher_engine=engine)
    driver.session.assert_not_called()


@pytest.mark.asyncio
async def test_forget_surfaces_server_deletion_failure():
    driver = MagicMock()
    session = AsyncMock()
    driver.session.return_value.__aenter__.return_value = session
    session.run.side_effect = RuntimeError("DETACH DELETE unsupported")
    memory = HydraDBMemory(driver, graph_id="memory-test", cypher_engine="legacy")
    with pytest.raises(RuntimeError, match="DETACH DELETE unsupported"):
        await memory.forget(100, 200)
