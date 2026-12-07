import pytest

from livekit.agents.voice.config_optimizer import Evaluation, optimize

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_optimizer_is_reproducible_and_does_not_mutate_baseline():
    baseline = {"endpoint": 0.0}
    calls = []

    async def evaluate(config, cases):
        calls.append(tuple(cases))
        return Evaluation(config["endpoint"], 10, 1)

    kwargs = dict(
        train_cases=["train"], heldout_cases=["heldout"], evaluate=evaluate,
        seed=13, max_trials=5,
    )
    first = await optimize(baseline, {"endpoint": (0, 1)}, **kwargs)
    second = await optimize(baseline, {"endpoint": (0, 1)}, **kwargs)
    assert first == second
    assert first.accepted
    assert baseline == {"endpoint": 0.0}
    assert calls.count(("heldout",)) == 4


@pytest.mark.asyncio
async def test_optimizer_rejects_heldout_latency_regression():
    async def evaluate(config, cases):
        v = config["endpoint"]
        return Evaluation(v, 10 + v, 1)

    result = await optimize(
        {"endpoint": 0}, {"endpoint": (0, 1)}, train_cases=["a"],
        heldout_cases=["b"], evaluate=evaluate, max_trials=2,
    )
    assert not result.accepted


@pytest.mark.asyncio
async def test_unchanged_configuration_is_not_accepted_on_noisy_holdout():
    heldout_calls = 0

    async def evaluate(config, cases):
        nonlocal heldout_calls
        if cases == ("heldout",):
            heldout_calls += 1
            return Evaluation(0.4 if heldout_calls == 1 else 0.9, 10, 1)
        return Evaluation(0.5, 10, 1)

    report = await optimize(
        {"endpoint": 0.0}, {"endpoint": (0, 1)},
        train_cases=["train"], heldout_cases=["heldout"], evaluate=evaluate,
    )
    assert report.candidate == report.baseline
    assert report.candidate_score == report.baseline_score
    assert not report.accepted
    assert heldout_calls == 1
