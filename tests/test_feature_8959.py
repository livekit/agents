from unittest.mock import Mock

import pytest

from livekit.agents.simulation import SimulationContext, SimulationDispatch

pytestmark = pytest.mark.unit


def test_structured_assertions_preserve_veto():
    ctx = SimulationContext(SimulationDispatch(), Mock())
    ctx.record_assertion("booking_state", False, details={"actual": 0})
    ctx.record_assertion("other", True)
    assert ctx.user_verdict is not None
    assert not ctx.user_verdict.success
    assert len(ctx.assertions) == 2
    assert ctx.assertions[0].check_id == "booking_state"
    with pytest.raises(ValueError):
        ctx.record_assertion("oversized", True, details={"text": "x" * 5000})
    assert len(ctx.assertions) == 2
