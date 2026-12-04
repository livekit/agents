"""Delegation on a call: the person talks to the front desk, which delegates to desks in their
own processes. Models and desk tools take real time and act only on what the framework shows
them (`framework/world.py`, `framework/policy.py`)."""

from .framework.world import World


async def test_a_desk_result_is_heard(world: World) -> None:
    flights = world.desk("flights")
    async with world.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.work(1.5)
        await flight.finish("Your flight to Lisbon is booked.")

        assert await call.hear() == "Your flight to Lisbon is booked."
        assert await flight.received() == ["Book a flight to Lisbon"]


async def test_a_live_desk_result_is_heard_after_its_tool_works_without_reporting(
    world: World,
) -> None:
    flights = world.desk("flights", inbox="live")
    async with world.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.work(1.5)
        await flight.finish("Your flight to Lisbon is booked.")

        assert await call.hear() == "Your flight to Lisbon is booked."
        assert await flight.received() == ["Book a flight to Lisbon"]


async def test_q7_a_cut_off_question_is_asked_again(world: World) -> None:
    flights = world.desk("flights")
    async with world.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask("Which day would you like to fly out to Lisbon?")

        speech = await call.hearing()
        await speech.heard("Which day")
        await call.say("Is breakfast included?", reply="Breakfast is included.")
        assert await call.hear() == "Breakfast is included."
        assert await call.hear() == "Which day would you like to fly out to Lisbon?"

        await call.say("Tuesday", answers=flight)
        assert await flight.received() == ["Book a flight to Lisbon", "Tuesday"]


async def test_two_tasks_at_once_on_one_live_desk_are_each_heard(world: World) -> None:
    travel = world.desk("travel", inbox="live")
    async with world.call() as call:
        await call.say("Book a flight to Lisbon", starts=travel)
        flight = await travel.task()
        # progress first: a live turn held without it fails worker-lost on its own
        await flight.update("Searching flights to Lisbon.")
        assert await call.hear() == "Searching flights to Lisbon."

        await call.say("Book a hotel in Lisbon", starts=travel)
        hotel = await travel.task()
        await hotel.update("Searching hotels in Lisbon.")
        assert await call.hear() == "Searching hotels in Lisbon."

        await flight.finish("Your flight to Lisbon is booked.")
        assert await call.hear() == "Your flight to Lisbon is booked."
        await hotel.finish("Your hotel in Lisbon is booked.")
        assert await call.hear() == "Your hotel in Lisbon is booked."
        assert await flight.received() == ["Book a flight to Lisbon"]
        assert await hotel.received() == ["Book a hotel in Lisbon"]
