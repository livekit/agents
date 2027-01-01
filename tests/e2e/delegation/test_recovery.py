"""Failure and recovery in delegation: backends that crash, stop, stall or lose their lease, a
frontend that restarts, a call that drops, and models that misbehave for one turn. Every agent is a
real process the test can kill, restart, pause or shut down; a framework timer of several seconds is
crossed with a skip of the host clock in every process (`Delegation.skip`). Models and backend tools
take real time. The models answer by the default rules in `policy.py` unless the scenario overrides
a reply. Case IDs are those of the delegation contract."""

import pytest

from . import FRONTEND, Call, Chat, Delegation
from .director import Backend, Start, Task

BOOK_FLIGHT = "Book a flight to Lisbon"
FLIGHT_BOOKED = "Your flight to Lisbon is booked."
HOTEL_BOOKED = "Your hotel in Lisbon is booked."
DEPART = "Which day do you fly out?"
CHECK_IN = "Which day do you check in?"
FLIGHT_CHARGE = "Charge 240 euros for the Lisbon flight"
TRIP = "Book a flight and a hotel in Lisbon"
PAY = "Pay for the flight"
CHARGE = "Charge 240 euros to the card ending 4242"
CHARGED = "Charged 240 euros."
# a lease lives 30 s on its holder's clock (`lk-agents-storage/src/thread/mod.rs`, `LeaseTiming`)
LEASE_TTL = 30.0
# a request waits 10 s for its answer, tried 4 times 0.1 s, 2 s and 2 s apart
# (`lk-agents-abi/src/types/connect.rs`, `DEFAULT_API_CONNECT_OPTIONS`)
SEND_BUDGET = 4 * 10.0 + 0.1 + 2.0 + 2.0 + 1.0
# a queued message waits a minute for its turn (`lk-agents-abi/src/a2a/options.rs`, `LEASE_WAIT_TIMEOUT`)
QUEUE_WAIT = 60.0
CRASH_FAILED = pytest.mark.choice(
    "A12: no terminal state is named for a crashed backend's task; this scenario expects failed, "
    "where worker-lost reconciliation could retry it instead"
)


async def flight_on_call(call: Call, flights: Backend) -> Task:
    await call.say(BOOK_FLIGHT, starts=flights)
    return await flights.task()


async def flight_in_chat(chat: Chat, flights: Backend) -> Task:
    await chat.send(BOOK_FLIGHT, starts=flights)
    return await flights.task()


async def proposed_charge(call: Call, payments: Backend) -> Task:
    """A payment whose backend proposes a charge; the person hears its read-back."""
    await call.say(PAY, starts=payments)
    charge = await payments.task()
    await charge.propose(CHARGE)
    assert await call.hear() == f"{CHARGE}?"
    return charge


@CRASH_FAILED
async def test_a12_a_backend_that_crashed_mid_task_settles_it_after_its_restart(
    delegation: Delegation,
) -> None:
    """The backend crashes while it books the flight, and starts again. The task ends as failed, the
    frontend's model is told why, and the request is not sent a second time."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        flight = await flight_on_call(call, flights)
        await flight.work(0.5)

        await delegation.kill(flights)
        await delegation.restart(flights)
        await flight.reached("failed")
        await delegation.told(FRONTEND, await flight.failure())
        assert await flight.received(now=True) == [BOOK_FLIGHT]
        assert list(flights.tasks.values()) == [flight]


@CRASH_FAILED
async def test_a12_a_live_backend_that_crashed_after_its_progress_settles_the_task(
    delegation: Delegation,
) -> None:
    """The person has heard that the search is running when the backend crashes. After its restart
    the task ends as failed, and the frontend's model is told why."""
    flights = delegation.backend("flights", inbox="live")
    async with delegation.call() as call:
        flight = await flight_on_call(call, flights)
        await flight.update("Searching flights to Lisbon.")
        assert await call.hear() == "Searching flights to Lisbon."

        await delegation.kill(flights)
        await delegation.restart(flights)
        await flight.reached("failed")
        await delegation.told(FRONTEND, await flight.failure())
        assert list(flights.tasks.values()) == [flight]


@CRASH_FAILED
async def test_a12_a_nested_backend_crash_reaches_the_frontend_through_the_middle_backend(
    delegation: Delegation,
) -> None:
    """The payments backend behind the flights backend crashes during a charge. The charge ends as
    failed and is not tried again, and the frontend's model is told why."""
    payments = delegation.backend("payments")
    flights = delegation.backend("flights", calls=[payments])
    async with delegation.call() as call:
        await call.say(BOOK_FLIGHT, starts=flights)
        flight = await flights.task()
        await flight.delegate(payments, FLIGHT_CHARGE)
        charge = await payments.task()
        await charge.work(0.5)

        await delegation.kill(payments)
        await delegation.restart(payments)
        await charge.reached("failed")
        await delegation.told(FRONTEND, await charge.failure())
        assert await charge.received(now=True) == [FLIGHT_CHARGE]
        assert list(payments.tasks.values()) == [charge]


async def test_a12_a_backend_shutting_down_finishes_its_running_task(
    delegation: Delegation,
) -> None:
    """The backend is told to shut down while it books a flight. It finishes the booking first, and
    the person hears it."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        flight = await flight_on_call(call, flights)
        await flight.work(0.5)

        delegation.shut_down(flights)
        await flight.work(0.5)
        await flight.finish(FLIGHT_BOOKED)
        assert await call.hear() == FLIGHT_BOOKED
        await delegation.exited(flights)


async def test_a12_a_backend_that_lost_its_lease_stops_its_turn_and_the_frontend_is_told(
    delegation: Delegation,
) -> None:
    """The backend freezes for longer than it may hold the conversation. When it wakes up it stops
    the booking, the task ends as failed, and the frontend's model is told why."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        flight = await flight_on_call(call, flights)
        await flight.work(0.5)

        # frozen past its lease, the holder finds the lease lost when it wakes
        delegation.pause(flights)
        await delegation.skip(LEASE_TTL + 1)
        delegation.resume(flights)
        await flight.cancelled()
        await flight.reached("failed")
        await delegation.told(FRONTEND, await flight.failure())
        assert list(flights.tasks.values()) == [flight]


async def test_a12_a_hung_up_task_is_continued_on_the_redialed_call(delegation: Delegation) -> None:
    """The person hangs up while a flight is being booked, then calls again. The same booking gets
    the day they now give."""
    flights = delegation.backend("flights")
    thread = await delegation.thread()
    async with delegation.call(thread=thread) as call:
        flight = await flight_on_call(call, flights)
        await flight.work(0.5)
    await flight.ask(DEPART)

    async with delegation.call(thread=thread) as call:
        await call.say("Fly out on Tuesday", changes=flight)
        assert await flight.received() == [BOOK_FLIGHT, "Fly out on Tuesday"]
        assert list(flights.tasks.values()) == [flight]


@pytest.mark.choice(
    "C1: without a task_id, automatic routing may continue or replace the running task; this "
    "scenario expects continue"
)
async def test_a12_a_frontend_restart_leaves_the_running_task_continuable(
    delegation: Delegation,
) -> None:
    """The frontend crashes and restarts while a flight is being booked. The person writes again,
    and the same booking gets their message."""
    flights = delegation.backend("flights")
    thread = await delegation.thread()
    async with delegation.chat(thread=thread) as chat:
        flight = await flight_in_chat(chat, flights)
        await flight.work(0.5)
        await delegation.kill(FRONTEND)
    await delegation.restart(FRONTEND)
    # the dead frontend's lease lapses
    await delegation.skip(LEASE_TTL)
    # the closed observer stopped nothing: the backend's tool works on and asks
    await flight.work(0.5)
    await flight.ask(DEPART)

    async with delegation.chat(thread=thread) as chat:
        await chat.send("Fly out on Tuesday", changes=flight)
        assert await flight.received() == [BOOK_FLIGHT, "Fly out on Tuesday"]
        assert list(flights.tasks.values()) == [flight]


async def test_a7_an_answer_the_backend_admitted_before_the_frontend_died_is_not_sent_again(
    delegation: Delegation,
) -> None:
    """The person's "Tuesday" has reached the backend when the frontend crashes. After the restart
    the backend does not get it again, and the booking goes on with their next message."""
    flights = delegation.backend("flights")
    thread = await delegation.thread()
    async with delegation.chat(thread=thread) as chat:
        flight = await flight_in_chat(chat, flights)
        await flight.ask(DEPART)
        assert await chat.read() == DEPART
        await chat.send("Tuesday", answers=flight)
        assert await flight.received() == [BOOK_FLIGHT, "Tuesday"]
        await delegation.kill(FRONTEND)
    await delegation.restart(FRONTEND)
    # the dead frontend's lease lapses
    await delegation.skip(LEASE_TTL)
    await flight.ask("Morning or evening?")

    async with delegation.chat(thread=thread) as chat:
        await chat.send("Morning, please", changes=flight)
        assert await flight.received() == [BOOK_FLIGHT, "Tuesday", "Morning, please"]
        assert list(flights.tasks.values()) == [flight]


async def test_a14_a_stalled_backend_does_not_hold_another_backends_question(
    delegation: Delegation,
) -> None:
    """The flights backend hangs while the hotels backend has a question. The person can complete
    the hotel booking, and hears of the flight once its backend is back."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.call() as call:
        await call.say(TRIP, starts=(flights, hotels))
        flight, hotel = await flights.task(), await hotels.task()
        await flight.work(0.3)
        delegation.pause(flights)

        await hotel.ask(CHECK_IN)
        assert await call.hear() == CHECK_IN
        await call.say("Friday", answers=hotel)
        assert await hotel.received() == [TRIP, "Friday"]
        await hotel.finish(HOTEL_BOOKED)
        assert await call.hear() == HOTEL_BOOKED

        delegation.resume(flights)
        await flight.finish(FLIGHT_BOOKED)
        assert await call.hear() == FLIGHT_BOOKED


async def test_a_request_queued_past_the_wait_timeout_fails_lease_timeout(
    delegation: Delegation,
) -> None:
    """A second flight waits behind the first until its time runs out. The person hears that it
    failed, and the first flight is still booked."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        flight = await flight_on_call(call, flights)
        await flight.work(0.3)
        await call.say("Book a flight to Porto", starts=flights)

        await delegation.skip(QUEUE_WAIT + 1)
        assert "lease-timeout" in await call.hear()
        assert list(flights.tasks.values()) == [flight]
        await flight.finish(FLIGHT_BOOKED)
        assert await call.hear() == FLIGHT_BOOKED


async def test_a_request_to_a_backend_that_never_answers_is_not_sent_after_it_recovers(
    delegation: Delegation,
) -> None:
    """The backend hangs until the person's request fails, and they ask again once it is back. Only
    the second request reaches the backend, so one flight is booked and not two."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        delegation.pause(flights)
        await call.say("Book a flight to Porto", starts=flights)
        await delegation.skip(SEND_BUDGET)
        # the tool error the framework reports (`lk-agents-abi/src/llm/tool_executor.rs`)
        await delegation.told(FRONTEND, "An internal error occurred")
        delegation.resume(flights)

        await call.say("Book a flight to Porto", starts=flights)
        porto = await flights.task()
        await porto.work(1.0)
        assert await porto.received(now=True) == ["Book a flight to Porto"]
        assert list(flights.tasks.values()) == [porto]


async def test_c1_a_tool_called_twice_for_one_request_starts_one_task(
    delegation: Delegation,
) -> None:
    """The frontend's model sends the same flight request twice at once. Only one booking starts,
    and the person hears its result."""
    flights = delegation.backend("flights")
    request: Start = {"start": "flights", "request": BOOK_FLIGHT}
    delegation.override(FRONTEND, request, request)
    async with delegation.call() as call:
        flight = await flight_on_call(call, flights)
        await flight.work(1.0)
        await flight.finish(FLIGHT_BOOKED)

        assert await call.hear() == FLIGHT_BOOKED
        assert list(flights.tasks.values()) == [flight]


async def test_a_backends_failure_is_read(delegation: Delegation) -> None:
    """No seats are left, so the booking fails. The person reads that reason in the chat."""
    flights = delegation.backend("flights")
    async with delegation.chat() as chat:
        flight = await flight_in_chat(chat, flights)
        await flight.fail("No seats are left to Lisbon.")

        await flight.reached("failed")
        assert "No seats are left to Lisbon." in await chat.read()


async def test_a1_two_answers_to_one_question_reach_its_task_once(delegation: Delegation) -> None:
    """The person gives the same answer on the call and in the chat at the same moment. The flight
    gets it once."""
    flights = delegation.backend("flights")
    thread = await delegation.thread()
    async with delegation.call(thread=thread) as call, delegation.chat(thread=thread) as chat:
        flight = await flight_on_call(call, flights)
        await flight.ask(DEPART)
        assert await call.hear() == DEPART

        async with call.speaking("Tuesday", answers=flight):
            await chat.send("Tuesday", answers=flight)
        # the window in which a second copy would arrive
        await flight.work(2.0)
        assert await flight.received(now=True) == [BOOK_FLIGHT, "Tuesday"]
        assert list(flights.tasks.values()) == [flight]


async def test_a3_an_invalid_routing_choice_keeps_the_question_pending(
    delegation: Delegation,
) -> None:
    """The routing model matches the person's answer to a question that does not exist. The frontend
    asks what they meant, and their next answer reaches the flight."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        flight = await flight_on_call(call, flights)
        await flight.ask(DEPART)
        assert await call.hear() == DEPART

        delegation.override(
            FRONTEND,
            {"call": "route_input_response", "arguments": {"candidates": [7], "unclear": False}},
            router=True,
        )
        await call.say("Tuesday", reply="Is that for the flight?")
        assert await call.hear() == "Is that for the flight?"
        await call.say("Tuesday for the flight", answers=flight)
        assert await flight.received() == [BOOK_FLIGHT, "Tuesday for the flight"]


async def test_an_answer_the_model_sends_without_its_task_id_reaches_the_asking_task(
    delegation: Delegation,
) -> None:
    """The person answers the flight's question, but the frontend's model sends the answer as if it
    were a new request. It still reaches the flight that asked, and no second booking starts."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        flight = await flight_on_call(call, flights)
        await flight.ask(DEPART)
        assert await call.hear() == DEPART

        delegation.override(FRONTEND, {"start": "flights", "request": "Tuesday"})
        await call.say("Tuesday", answers=flight)
        assert await flight.received() == [BOOK_FLIGHT, "Tuesday"]
        assert list(flights.tasks.values()) == [flight]


async def test_a4_one_turn_answers_a_question_and_starts_other_work(delegation: Delegation) -> None:
    """In one sentence the person answers the flight's question and asks for a taxi. The flight gets
    its answer, and the taxi request starts as well."""
    flights, taxis = delegation.backend("flights"), delegation.backend("taxis")
    async with delegation.call() as call:
        flight = await flight_on_call(call, flights)
        await flight.ask(DEPART)
        assert await call.hear() == DEPART

        words = "Tuesday, and book a taxi to the airport"
        await call.say(words, answers=flight, starts=taxis)
        assert await flight.received() == [BOOK_FLIGHT, words]
        ride = await taxis.task()
        assert await ride.received() == [words]


async def test_a9_a_result_withdraws_the_progress_it_overtook(delegation: Delegation) -> None:
    """The backend reports progress and then finishes, all while the frontend is talking about
    breakfast. The person hears only the booking, not the outdated report."""
    flights = delegation.backend("flights")
    breakfast = "Breakfast is included every morning, from seven until half past ten."
    async with delegation.call() as call:
        flight = await flight_on_call(call, flights)
        await call.say("Is breakfast included?", reply=breakfast)
        speech = await call.hearing()

        await flight.update("Checking availability.")
        await flight.finish(FLIGHT_BOOKED)
        await speech.heard(breakfast)
        assert await call.hear() == FLIGHT_BOOKED


async def test_a10_a_yes_to_the_read_back_runs_the_action_once(delegation: Delegation) -> None:
    """The person hears what will be charged and says yes. The card is charged once, and they hear
    that."""
    payments = delegation.backend("payments")
    async with delegation.call() as call:
        charge = await proposed_charge(call, payments)

        await call.say("Yes", approves=charge)
        assert await charge.received() == [PAY, "Yes"]
        await charge.finish(CHARGED)
        assert await call.hear() == CHARGED
        assert charge.acted == [CHARGE]


async def test_a10_a_no_to_the_read_back_runs_nothing(delegation: Delegation) -> None:
    """The person hears what will be charged and says no. Nothing is charged, and they hear that."""
    payments = delegation.backend("payments")
    async with delegation.call() as call:
        charge = await proposed_charge(call, payments)

        await call.say("No", answers=charge)
        assert await charge.received() == [PAY, "No"]
        await charge.finish("Nothing was charged.")
        assert await call.hear() == "Nothing was charged."
        assert charge.acted == []


async def test_a10_a_side_question_leaves_the_read_back_open_and_runs_nothing(
    delegation: Delegation,
) -> None:
    """Asked to confirm a charge, the person first asks whether the fare is refundable. Nothing is
    charged until they say yes, and then it is charged once."""
    payments = delegation.backend("payments")
    async with delegation.call() as call:
        charge = await proposed_charge(call, payments)

        await call.say("Is the fare refundable?", reply="The fare is refundable.")
        assert await call.hear() == "The fare is refundable."
        assert await charge.received(now=True) == [PAY]
        assert charge.acted == []
        await call.say("Yes", approves=charge)
        await charge.finish(CHARGED)
        assert await call.hear() == CHARGED
        assert charge.acted == [CHARGE]


async def test_a10_a_yes_does_not_approve_the_action_with_changed_arguments(
    delegation: Delegation,
) -> None:
    """The person approves 240 euros, but the backend's model then tries to charge 260. They are
    asked again, and nothing is charged until they approve the new amount."""
    payments = delegation.backend("payments")
    changed = "Charge 260 euros to the card ending 4242"
    async with delegation.call() as call:
        charge = await proposed_charge(call, payments)

        # the backend's model answers the yes with the action at another amount
        delegation.override("payments", {"call": "act", "arguments": {"action": changed}})
        await call.say("Yes", approves=charge)
        assert await call.hear() == f"{changed}?"
        assert charge.acted == []
        await call.say("Yes, that's right", approves=charge)
        await charge.finish("Charged 260 euros.")
        assert await call.hear() == "Charged 260 euros."
        assert charge.acted == [changed]


@pytest.mark.parametrize("named", ["unknown", "another backend's", "ended"])
async def test_a11_only_a_known_ended_task_can_start_a_fresh_follow_up(
    delegation: Delegation, named: str
) -> None:
    """The person adds a late checkout, and the frontend's model sends it under an unknown task,
    another backend's or the hotel booking that has ended. Only the ended one starts new work; the
    others are refused."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.chat() as chat:
        await chat.send("Book a hotel in Lisbon", starts=hotels)
        hotel = await hotels.task()
        await hotel.finish(HOTEL_BOOKED)
        assert await chat.read() == HOTEL_BOOKED
        flight = await flight_in_chat(chat, flights)
        await flight.ask(DEPART)
        assert await chat.read() == DEPART

        task_id = {"unknown": "AST_unknown", "another backend's": flight.id, "ended": hotel.id}[
            named
        ]
        words = "Add a late checkout"
        delegation.override(FRONTEND, {"send": "hotels", "request": words, "task": task_id})
        await chat.send(words, changes=hotel)
        if named == "ended":
            follow_up = await hotels.task()
            assert follow_up.id != hotel.id
            assert await follow_up.received() == [words]
            await follow_up.finish("Late checkout added.")
            assert await chat.read() == "Late checkout added."
            assert list(hotels.tasks.values()) == [hotel, follow_up]
        else:
            await delegation.told(FRONTEND, "the task is unknown on this remote")
            assert list(hotels.tasks.values()) == [hotel]
        assert await hotel.received(now=True) == ["Book a hotel in Lisbon"]
        assert await flight.received(now=True) == [BOOK_FLIGHT]
