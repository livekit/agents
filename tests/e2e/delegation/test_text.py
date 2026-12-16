"""Delegation in text, and a call and text on one conversation: the person writes to the frontend's
text door, or calls it, on one thread; the frontend delegates to backends in their own processes.
Models and backend tools take real time. The models answer by the default rules in `policy.py`
unless the scenario overrides a reply. Case IDs are those of the delegation contract. The frontend's
text door is on its default inbox (`queue`) unless a scenario names one."""

import pytest

from . import FRONTEND, Chat, Delegation
from .director import Backend, Inbox, Task

BOOK_FLIGHT = "Book a flight to Lisbon"
BOOK_HOTEL = "Book a hotel in Lisbon"
FLIGHT_BOOKED = "Your flight to Lisbon is booked."
HOTEL_BOOKED = "Your hotel in Lisbon is booked."
SEARCHING = "Searching flights to Lisbon."
HOLDING = "Holding a seat on the morning flight."
DEPART = "Which day do you fly out?"
BREAKFAST = "Breakfast is included."
CANCELLED = "The task is cancelled; it has stopped."
CONTINUED = pytest.mark.choice(
    "C1: without a task_id, automatic routing may continue or replace the running task; this "
    "scenario expects continue"
)


async def flight_request(chat: Chat, flights: Backend) -> Task:
    await chat.send(BOOK_FLIGHT, starts=flights)
    return await flights.task()


async def test_a_typed_request_reads_its_backends_result(delegation: Delegation) -> None:
    flights = delegation.backend("flights")
    async with delegation.chat() as chat:
        flight = await flight_request(chat, flights)
        await flight.work(1.5)
        await flight.finish(FLIGHT_BOOKED)

        assert await chat.read() == FLIGHT_BOOKED
        assert await flight.received() == [BOOK_FLIGHT]


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_a_slow_backends_result_is_read(delegation: Delegation, inbox: Inbox) -> None:
    flights = delegation.backend("flights", inbox=inbox)
    async with delegation.chat() as chat:
        flight = await flight_request(chat, flights)
        await flight.work(3.0)
        await flight.finish(FLIGHT_BOOKED)

        assert await chat.read() == FLIGHT_BOOKED
        assert await flight.received() == [BOOK_FLIGHT]


async def test_a_progress_note_is_read_before_the_result_and_starts_no_other_task(
    delegation: Delegation,
) -> None:
    flights = delegation.backend("flights")
    async with delegation.chat() as chat:
        flight = await flight_request(chat, flights)
        await flight.update(SEARCHING)
        assert await chat.read() == SEARCHING

        await flight.work(1.0)
        await flight.finish(FLIGHT_BOOKED)
        assert await chat.read() == FLIGHT_BOOKED
        assert await flight.received() == [BOOK_FLIGHT]
        assert list(flights.tasks.values()) == [flight]


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_a_backends_second_update_is_read(delegation: Delegation, inbox: Inbox) -> None:
    flights = delegation.backend("flights", inbox=inbox)
    async with delegation.chat() as chat:
        flight = await flight_request(chat, flights)
        await flight.update(SEARCHING)
        assert await chat.read() == SEARCHING

        await flight.update(HOLDING)
        assert await chat.read() == HOLDING
        await flight.finish(FLIGHT_BOOKED)
        assert await chat.read() == FLIGHT_BOOKED


async def test_a_live_backends_result_is_read_alone_after_its_model_said_an_update(
    delegation: Delegation,
) -> None:
    flights = delegation.backend("flights", inbox="live")
    async with delegation.chat() as chat:
        flight = await flight_request(chat, flights)
        await flight.update(SEARCHING)
        assert await chat.read() == SEARCHING

        await flight.finish(FLIGHT_BOOKED)
        # the answer finalizes the streamed text, not added to it (`docs/agents.md`, `run_stream`)
        assert await chat.read() == FLIGHT_BOOKED


async def test_a_live_backends_update_stays_before_its_result_in_what_its_model_is_shown(
    delegation: Delegation,
) -> None:
    flights = delegation.backend("flights", inbox="live")
    async with delegation.chat() as chat:
        flight = await flight_request(chat, flights)
        await flight.update(SEARCHING)
        assert await chat.read() == SEARCHING
        await flight.finish(FLIGHT_BOOKED)
        await flight.reached("completed")

        # the model's own replies are left out: they repeat what it was told
        told = "\n".join(
            line
            for line in delegation.requests(flights)[-1].shown
            if not line.startswith("assistant: ")
        )
        assert SEARCHING in told and FLIGHT_BOOKED in told, told
        assert told.index(SEARCHING) < told.index(FLIGHT_BOOKED), told


async def test_a_backends_question_is_answered_in_text(delegation: Delegation) -> None:
    flights = delegation.backend("flights")
    async with delegation.chat() as chat:
        flight = await flight_request(chat, flights)
        await flight.ask(DEPART)
        assert await chat.read() == DEPART

        await chat.send("Tuesday", answers=flight)
        assert await flight.received() == [BOOK_FLIGHT, "Tuesday"]
        await flight.finish(FLIGHT_BOOKED)
        assert await chat.read() == FLIGHT_BOOKED
        assert list(flights.tasks.values()) == [flight]


@pytest.mark.parametrize("frontend", ["queue", "batch", "live"])
@CONTINUED
async def test_t1_a_burst_of_details_reaches_the_running_task(
    delegation: Delegation, frontend: Inbox
) -> None:
    delegation.frontend_inbox = frontend
    restaurant = delegation.backend("restaurant", inbox="live")
    async with delegation.chat() as chat:
        await chat.send("Book dinner on Friday", starts=restaurant)
        table = await restaurant.task()
        await chat.send("Seven people", changes=table)
        await chat.send("At eight", changes=table)
        # progress first: a live turn held without it fails worker-lost on its own
        await table.update("Looking for a table on Friday.")
        assert await chat.read() == "Looking for a table on Friday."

        assert await table.received() == ["Book dinner on Friday", "Seven people", "At eight"]
        assert list(restaurant.tasks.values()) == [table]


@pytest.mark.parametrize("frontend", ["queue", "live"])
async def test_a_second_request_starts_while_the_first_works(
    delegation: Delegation, frontend: Inbox
) -> None:
    delegation.frontend_inbox = frontend
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.chat() as chat:
        flight = await flight_request(chat, flights)
        await chat.send(BOOK_HOTEL, starts=hotels)
        hotel = await hotels.task()

        await hotel.finish(HOTEL_BOOKED)
        assert await chat.read() == HOTEL_BOOKED
        await flight.finish(FLIGHT_BOOKED)
        assert await chat.read() == FLIGHT_BOOKED


@pytest.mark.parametrize("frontend", ["queue", "live"])
async def test_a_side_question_is_answered_while_the_backend_works(
    delegation: Delegation, frontend: Inbox
) -> None:
    delegation.frontend_inbox = frontend
    flights = delegation.backend("flights")
    async with delegation.chat() as chat:
        flight = await flight_request(chat, flights)
        await flight.work(0.5)

        await chat.send("Is breakfast included?", reply=BREAKFAST)
        assert await chat.read() == BREAKFAST
        await flight.finish(FLIGHT_BOOKED)
        assert await chat.read() == FLIGHT_BOOKED
        assert await flight.received() == [BOOK_FLIGHT]


@CONTINUED
async def test_c1_a_typed_change_reaches_the_running_task(delegation: Delegation) -> None:
    restaurant = delegation.backend("restaurant", inbox="live")
    async with delegation.chat() as chat:
        await chat.send("Find a table on Friday for six", starts=restaurant)
        table = await restaurant.task()
        # progress first: a live turn held without it fails worker-lost on its own
        await table.update("Looking for a table on Friday.")
        assert await chat.read() == "Looking for a table on Friday."

        await chat.send("Make it Saturday", changes=table)
        assert await table.received() == ["Find a table on Friday for six", "Make it Saturday"]
        assert list(restaurant.tasks.values()) == [table]


async def test_c2_a_typed_change_that_answers_the_open_question_continues_its_task(
    delegation: Delegation,
) -> None:
    restaurant = delegation.backend("restaurant")
    async with delegation.chat() as chat:
        await chat.send("Find a table on Friday", starts=restaurant)
        table = await restaurant.task()
        await table.ask("Friday at seven or at nine?")
        assert await chat.read() == "Friday at seven or at nine?"

        await chat.send("Actually Saturday", answers=table)
        assert await table.received() == ["Find a table on Friday", "Actually Saturday"]
        await table.finish("Your table on Saturday is booked.")
        assert await chat.read() == "Your table on Saturday is booked."
        assert list(restaurant.tasks.values()) == [table]


async def test_c3_a_correction_typed_after_the_backend_asked_its_next_question_reaches_its_task(
    delegation: Delegation,
) -> None:
    flights = delegation.backend("flights")
    async with delegation.chat() as chat:
        flight = await flight_request(chat, flights)
        await flight.ask(DEPART)
        assert await chat.read() == DEPART
        await chat.send("Tuesday", answers=flight)
        assert await flight.received() == [BOOK_FLIGHT, "Tuesday"]
        await flight.ask("Morning or evening?")
        assert await chat.read() == "Morning or evening?"

        await chat.send("Sorry, Wednesday", changes=flight)
        assert await flight.received() == [BOOK_FLIGHT, "Tuesday", "Sorry, Wednesday"]
        assert list(flights.tasks.values()) == [flight]


async def test_q6_a_typed_cancel_stops_a_task_waiting_for_an_answer(delegation: Delegation) -> None:
    flights = delegation.backend("flights")
    async with delegation.chat() as chat:
        flight = await flight_request(chat, flights)
        await flight.ask(DEPART)
        assert await chat.read() == DEPART

        await chat.send("Forget the flight", cancels=flight)
        await flight.reached("canceled")
        await delegation.told(FRONTEND, CANCELLED)


async def test_s2_a_typed_cancel_stops_the_running_task(delegation: Delegation) -> None:
    flights = delegation.backend("flights")
    async with delegation.chat() as chat:
        flight = await flight_request(chat, flights)
        await flight.work(0.5)

        await chat.send("Forget the flight", cancels=flight)
        await flight.reached("canceled")


async def test_a_typed_request_for_two_backends_reads_both_results(delegation: Delegation) -> None:
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.chat() as chat:
        await chat.send("Book a flight and a hotel in Lisbon", starts=(flights, hotels))
        flight, hotel = await flights.task(), await hotels.task()
        await hotel.finish(HOTEL_BOOKED)
        await flight.finish(FLIGHT_BOOKED)

        assert await chat.read() in (
            f"{FLIGHT_BOOKED} {HOTEL_BOOKED}",
            f"{HOTEL_BOOKED} {FLIGHT_BOOKED}",
        )


async def test_a14_one_backends_question_is_read_while_the_other_backend_works(
    delegation: Delegation,
) -> None:
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.chat() as chat:
        await chat.send("Book a flight and a hotel in Lisbon", starts=(flights, hotels))
        flight, hotel = await flights.task(), await hotels.task()
        await flight.ask(DEPART)
        assert await chat.read() == DEPART

        await chat.send("Tuesday", answers=flight)
        assert await flight.received() == ["Book a flight and a hotel in Lisbon", "Tuesday"]
        await hotel.finish(HOTEL_BOOKED)
        await flight.finish(FLIGHT_BOOKED)
        read = [await chat.read()]
        if FLIGHT_BOOKED not in read[0] or HOTEL_BOOKED not in read[0]:
            read.append(await chat.read())
        assert FLIGHT_BOOKED in " ".join(read) and HOTEL_BOOKED in " ".join(read)


async def test_t2_a_question_heard_on_the_call_is_answered_in_text(delegation: Delegation) -> None:
    flights = delegation.backend("flights")
    thread = await delegation.thread()
    async with delegation.call(thread=thread) as call, delegation.chat(thread=thread) as chat:
        await call.say(BOOK_FLIGHT, starts=flights)
        flight = await flights.task()
        await flight.ask("What email should the confirmation go to?")
        assert await call.hear() == "What email should the confirmation go to?"

        await chat.send("alex@example.com", answers=flight)
        assert await flight.received() == [BOOK_FLIGHT, "alex@example.com"]
        await flight.finish(FLIGHT_BOOKED)
        assert await call.hear() == FLIGHT_BOOKED
        assert list(flights.tasks.values()) == [flight]


# TODO: needs a livekit-server with livekit/livekit#5160; red on a released server
async def test_t2_a_question_read_in_text_is_answered_on_the_call(delegation: Delegation) -> None:
    flights = delegation.backend("flights")
    thread = await delegation.thread()
    async with delegation.chat(thread=thread) as chat:
        flight = await flight_request(chat, flights)
        await flight.ask(DEPART)
        assert await chat.read() == DEPART

        async with delegation.call(thread=thread) as call:
            await call.say("Tuesday", answers=flight)
            assert await flight.received() == [BOOK_FLIGHT, "Tuesday"]
            assert list(flights.tasks.values()) == [flight]


async def test_a_typed_requests_result_is_read_while_the_person_is_on_the_call(
    delegation: Delegation,
) -> None:
    flights = delegation.backend("flights")
    thread = await delegation.thread()
    async with delegation.chat(thread=thread) as chat:
        flight = await flight_request(chat, flights)
        async with delegation.call(thread=thread):
            await flight.work(1.0)
            await flight.finish(FLIGHT_BOOKED)
            assert await chat.read() == FLIGHT_BOOKED


# TODO: needs a livekit-server with livekit/livekit#5160; red on a released server
async def test_r4_a_task_left_running_by_the_call_is_continued_in_text(
    delegation: Delegation,
) -> None:
    flights = delegation.backend("flights")
    thread = await delegation.thread()
    async with delegation.call(thread=thread) as call:
        await call.say(BOOK_FLIGHT, starts=flights)
        flight = await flights.task()
        await flight.work(0.5)
    await flight.ask(DEPART)

    async with delegation.chat(thread=thread) as chat:
        await chat.send("Fly out on Tuesday", changes=flight)
        assert await flight.received() == [BOOK_FLIGHT, "Fly out on Tuesday"]
        await flight.finish(FLIGHT_BOOKED)
        assert await chat.read() == FLIGHT_BOOKED
        assert list(flights.tasks.values()) == [flight]


async def test_t3_speech_and_text_at_once_are_each_answered(delegation: Delegation) -> None:
    flights = delegation.backend("flights")
    thread = await delegation.thread()
    async with delegation.call(thread=thread) as call, delegation.chat(thread=thread) as chat:
        await call.say(BOOK_FLIGHT, starts=flights)
        flight = await flights.task()

        async with call.speaking("Is breakfast included?", reply=BREAKFAST):
            await chat.send("Is there parking?", reply="Yes, there is parking.")
        assert await call.hear() == BREAKFAST
        assert await chat.read() == "Yes, there is parking."
        await flight.finish(FLIGHT_BOOKED)
        assert await call.hear() == FLIGHT_BOOKED


async def test_t4_text_typed_while_the_frontend_speaks_is_answered(
    delegation: Delegation,
) -> None:
    flights = delegation.backend("flights")
    thread = await delegation.thread()
    async with delegation.call(thread=thread) as call, delegation.chat(thread=thread) as chat:
        await call.say(BOOK_FLIGHT, starts=flights)
        flight = await flights.task()
        await flight.update("I'm searching every flight to Lisbon for the dates you gave me.")
        speech = await call.hearing()
        await speech.heard("I'm searching")

        await chat.send("Is breakfast included?", reply=BREAKFAST)
        assert await chat.read() == BREAKFAST
        assert await flight.state() != "canceled"
        await flight.finish(FLIGHT_BOOKED)
        assert await call.hear() == FLIGHT_BOOKED
