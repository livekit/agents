import pytest

from livekit.agents.voice.graph_policy import RetrievalPolicy, Score, improve_policy

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_policy_search_is_seeded_and_heldout_is_not_tuned():
    baseline = RetrievalPolicy(2, 16, 0.5)
    calls = []

    async def evaluate(policy, cases):
        calls.append(cases)
        return Score(policy.hops / 8, 1, 50)

    kwargs = dict(train_cases=["a"], heldout_cases=["b"], evaluate=evaluate,
                  seed=5, max_trials=20)
    first = await improve_policy(baseline, **kwargs)
    second = await improve_policy(baseline, **kwargs)
    assert first == second
    assert first.accepted
    assert first.evaluated <= 20
    assert calls.count(("b",)) == 4
    assert baseline.hops == 2


@pytest.mark.asyncio
async def test_heldout_regression_is_rejected():
    baseline = RetrievalPolicy(2, 16, 0.5)

    async def evaluate(policy, cases):
        return Score(policy.hops / 8, 1, 50 if cases == ("a",) else 50 + policy.hops)

    report = await improve_policy(
        baseline, train_cases=["a"], heldout_cases=["b"], evaluate=evaluate,
        seed=5,
    )
    assert not report.accepted
    with pytest.raises(ValueError):
        await improve_policy(
            baseline, train_cases=["a"], heldout_cases=["a"], evaluate=evaluate,
        )


@pytest.mark.asyncio
async def test_unchanged_policy_cannot_pass_noisy_holdout():
    baseline = RetrievalPolicy(2, 16, 0.5)
    heldout_calls = 0

    async def evaluate(policy, cases):
        nonlocal heldout_calls
        if cases == ("b",):
            heldout_calls += 1
            return Score(0.4 if heldout_calls == 1 else 0.9, 1, 50)
        return Score(0.5, 1, 50)

    report = await improve_policy(
        baseline, train_cases=["a"], heldout_cases=["b"], evaluate=evaluate,
    )
    assert report.candidate == baseline
    assert report.candidate_score == report.baseline_score
    assert not report.accepted
    assert heldout_calls == 1
