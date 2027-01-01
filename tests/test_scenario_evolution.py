import pytest

from livekit.agents.scenario_evolution import evolve

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_evolution_is_bounded_reproducible_and_deduplicated():
    calls = []

    async def evaluate(variant):
        calls.append(variant)
        return False

    ids = ["baseline-1"]
    first = await evolve(ids, ["silence"], evaluate=evaluate, seed=1, max_evaluations=12)
    assert len(calls) <= 12
    assert len({v.signature for v in first}) == len(first)
    assert all(v.parent_id == ids[0] for v in first)
    second = await evolve(ids, ["silence"], evaluate=evaluate, seed=1, max_evaluations=12)
    assert first == second
    assert ids == ["baseline-1"]


@pytest.mark.asyncio
async def test_passing_variants_are_not_retained():
    async def evaluate(variant):
        return True

    assert await evolve(["base"], ["tool_error"], evaluate=evaluate) == ()
