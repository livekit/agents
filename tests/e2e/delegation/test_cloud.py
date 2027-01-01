"""A delegation on LiveKit Cloud, through the configured project (`LIVEKIT_URL`, key and
secret): its rooms, endpoint routing and AgentDB. Without those variables the test skips."""

from . import FRONTEND, Delegation

FLIGHT_BOOKED = "Your flight to Lisbon is booked."
# how long the call stays quiet after the result, in which a second copy would be heard
QUIET_SECONDS = 5.0


# TODO: red on AgentDB: the frontend commits a storage run per streamed event of the result
async def test_a_call_hears_once_the_result_of_a_backend_in_the_frontends_worker(
    delegation: Delegation,
) -> None:
    """The flights backend runs inside the frontend's worker on LiveKit Cloud. The person hears the
    booking, and does not hear it a second time."""
    delegation.cloud = True
    flights = delegation.backend("flights", worker=FRONTEND)
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.finish(FLIGHT_BOOKED)

        assert await call.hear() == FLIGHT_BOOKED
        await call.hears_nothing(QUIET_SECONDS)
        await flight.reached("completed")
