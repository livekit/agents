import pytest

from livekit.agents.utils.exp_filter import ExpFilter

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("alpha", [0.0, -1.0, 2.0, float("nan"), float("inf")])
def test_invalid_alpha_does_not_mutate_filter(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha must be"):
        ExpFilter(alpha)

    for method in ("update_base", "reset"):
        f = ExpFilter(0.5, initial=10.0)
        with pytest.raises(ValueError, match="alpha must be"):
            getattr(f, method)(alpha=alpha)
        assert f.value == 10.0
        assert f.apply(1, 20.0) == 15.0


def test_valid_alpha_mutation() -> None:
    f = ExpFilter(0.5, initial=10.0)
    f.update_base(1.0)
    assert f.apply(1, 20.0) == 10.0
    f.reset(alpha=0.25, initial=10.0)
    assert f.apply(1, 20.0) == 17.5
