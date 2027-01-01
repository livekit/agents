"""Delegation with several backends: two backends side by side, two backends that both call a shared
nested backend, each backend in its own process, and a backend in the frontend's process. Models and
backend tools take real time. The models answer by the default rules in `policy.py` unless the
scenario overrides a reply. Case IDs are those of the delegation contract."""

import pytest

from . import FRONTEND, Call, Delegation
from .director import Backend, Inbox, Task

DEPART = "Which day do you fly out?"
CHECK_IN = "Which day do you check in?"
PICK_UP = "Which day do you pick up the car?"
CARD = "Which card should I charge?"
FLIGHT_BOOKED = "Your flight to Lisbon is booked."
HOTEL_BOOKED = "Your hotel in Lisbon is booked."
FLIGHT_CHARGE = "Charge 240 euros for the Lisbon flight"
CANCELLED = "The task is cancelled; it has stopped."
TRIP = "Book a flight and a hotel in Lisbon"
ONE_PER_TURN = pytest.mark.choice(
    "Q1: the frontend can merge related questions, also from two backends, into one prompt; this "
    "scenario expects it to ask each backend's question in a turn of its own"
)


async def trip(call: Call, flights: Backend, hotels: Backend) -> tuple[Task, Task]:
    """A flight and a hotel, requested in one turn, each on its own backend."""
    await call.say(TRIP, starts=(flights, hotels))
    return await flights.task(), await hotels.task()


async def two_questions(call: Call, flight: Task, hotel: Task) -> None:
    """Flights' question, then hotels' after the person's side question; whether the passed
    question is asked again with it is the application's policy."""
    await flight.ask(DEPART)
    assert await call.hear() == DEPART
    async with call.speaking("Is breakfast included?", reply="Breakfast is included."):
        await hotel.ask(CHECK_IN)
    assert await call.hear() == "Breakfast is included."
    assert (await call.hear()).endswith(CHECK_IN)


async def charged_flight(call: Call, flights: Backend, payments: Backend) -> tuple[Task, Task]:
    """A flight whose backend hands its payment to the nested payments backend."""
    await call.say("Book a flight to Lisbon", starts=flights)
    flight = await flights.task()
    await flight.delegate(payments, FLIGHT_CHARGE)
    return flight, await payments.task()


async def test_a_request_for_two_backends_in_one_turn_reaches_each(delegation: Delegation) -> None:
    """The person asks for a flight and a hotel in one sentence. Each backend gets the whole
    request, and the person hears both bookings."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.call() as call:
        flight, hotel = await trip(call, flights, hotels)
        await flight.finish(FLIGHT_BOOKED)
        assert await call.hear() == FLIGHT_BOOKED
        await hotel.finish(HOTEL_BOOKED)
        assert await call.hear() == HOTEL_BOOKED
        assert await flight.received() == [TRIP]
        assert await hotel.received() == [TRIP]


async def test_requests_for_two_backends_in_two_turns_each_return_their_result(
    delegation: Delegation,
) -> None:
    """The person asks for a flight, then for a hotel while the flight is still being booked. The
    hotel is ready first and is heard first; the flight follows."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await call.say("Book a hotel in Lisbon", starts=hotels)
        hotel = await hotels.task()
        await hotel.work(1.0)
        await hotel.finish(HOTEL_BOOKED)
        assert await call.hear() == HOTEL_BOOKED
        await flight.finish(FLIGHT_BOOKED)
        assert await call.hear() == FLIGHT_BOOKED
        assert await flight.received() == ["Book a flight to Lisbon"]
        assert await hotel.received() == ["Book a hotel in Lisbon"]


async def test_the_reply_to_a_backends_result_can_start_work_on_another_backend(
    delegation: Delegation,
) -> None:
    """A trip needs a flight and a hotel. When the flight's result arrives, the frontend's reply
    books the hotel without the person asking again."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await call.acknowledgement()
        # the frontend answers the flight's result by booking the hotel the trip also needs
        delegation.override(
            FRONTEND, {"call": "hotels", "arguments": {"request": "Book a hotel in Lisbon"}}
        )
        await flight.finish(FLIGHT_BOOKED)

        hotel = await hotels.task()
        assert await hotel.received() == ["Book a hotel in Lisbon"]


@ONE_PER_TURN
async def test_q1_questions_from_two_backends_are_asked_one_per_turn(
    delegation: Delegation,
) -> None:
    """Flights and hotels each come up with a question while the person asks about breakfast. The
    person is asked about the flight, and about the hotel only once they have answered."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.call() as call:
        flight, hotel = await trip(call, flights, hotels)
        async with call.speaking("Is breakfast included?", reply="Breakfast is included."):
            await flight.ask(DEPART)
            await hotel.work(0.3)
            await hotel.ask(CHECK_IN)

        assert await call.hear() == f"Breakfast is included. {DEPART}"
        # the hotel's question waits for the person's next turn
        await call.hears_nothing(3.0)
        await call.say("Tuesday for the flight", answers=flight)
        assert await call.hear() == CHECK_IN
        await call.say("Wednesday for the hotel", answers=hotel)
        assert await hotel.received() == [TRIP, "Wednesday for the hotel"]
        assert await flight.received() == [TRIP, "Tuesday for the flight"]


@ONE_PER_TURN
async def test_q1_questions_from_three_backends_are_asked_one_per_turn_in_arrival_order(
    delegation: Delegation,
) -> None:
    """Three backends each come up with a question while the person is speaking. The person is asked
    one per turn, the oldest first, and each answer goes to the booking it is about."""
    flights, hotels, cars = (
        delegation.backend("flights"),
        delegation.backend("hotels"),
        delegation.backend("cars"),
    )
    async with delegation.call() as call:
        flight, hotel = await trip(call, flights, hotels)
        await call.say("Rent a car in Lisbon", starts=cars)
        car = await cars.task()
        async with call.speaking("Is breakfast included?", reply="Breakfast is included."):
            await flight.ask(DEPART)
            await hotel.work(0.3)
            await hotel.ask(CHECK_IN)
            await car.work(0.3)
            await car.ask(PICK_UP)

        assert await call.hear() == f"Breakfast is included. {DEPART}"
        await call.say("Tuesday for the flight", answers=flight)
        assert await call.hear() == CHECK_IN
        # the car's question waits for the person's next turn
        await call.hears_nothing(3.0)
        await call.say("Wednesday for the hotel", answers=hotel)
        assert await call.hear() == PICK_UP
        await call.say("Thursday for the car", answers=car)
        assert await car.received() == ["Rent a car in Lisbon", "Thursday for the car"]
        assert await hotel.received() == [TRIP, "Wednesday for the hotel"]
        assert await flight.received() == [TRIP, "Tuesday for the flight"]


async def test_q3_an_answer_naming_its_backend_reaches_only_that_backend(
    delegation: Delegation,
) -> None:
    """The person has heard a question about the flight and one about the hotel, and answers the
    flight's by name. Only the flight gets that answer, and the hotel gets its own later."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.call() as call:
        flight, hotel = await trip(call, flights, hotels)
        await two_questions(call, flight, hotel)

        await call.say("Tuesday for the flight", answers=flight)
        assert await flight.received() == [TRIP, "Tuesday for the flight"]
        assert await hotel.received(now=True) == [TRIP]
        await call.say("Wednesday for the hotel", answers=hotel)
        assert await hotel.received() == [TRIP, "Wednesday for the hotel"]


async def test_q3_one_answer_for_two_backends_reaches_each(delegation: Delegation) -> None:
    """The person has heard a question about the flight and one about the hotel, and says "Tuesday
    for both". Each backend gets that answer."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.call() as call:
        flight, hotel = await trip(call, flights, hotels)
        await two_questions(call, flight, hotel)

        await call.say("Tuesday for both", answers=(flight, hotel))
        assert await flight.received() == [TRIP, "Tuesday for both"]
        assert await hotel.received() == [TRIP, "Tuesday for both"]


async def test_q3_an_answer_that_fits_both_backends_questions_is_clarified(
    delegation: Delegation,
) -> None:
    """The person has heard two questions about a day and says only "Tuesday". The frontend asks
    which one they mean, and neither booking gets the word."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.call() as call:
        flight, hotel = await trip(call, flights, hotels)
        await two_questions(call, flight, hotel)

        await call.say("Tuesday", unclear=True, reply="For the flight or the hotel?")
        assert await call.hear() == "For the flight or the hotel?"
        assert await flight.received(now=True) == [TRIP]
        assert await hotel.received(now=True) == [TRIP]


async def test_q5_another_backends_question_is_not_held_for_the_answered_backends_follow_up(
    delegation: Delegation,
) -> None:
    """The hotel's question comes in while the person answers the flight's. They hear it within two
    seconds, not after a wait for the flight's next question."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.call() as call:
        flight, hotel = await trip(call, flights, hotels)
        await flight.ask(DEPART)
        assert await call.hear() == DEPART

        async with call.speaking("Tuesday", answers=flight):
            await hotel.ask(CHECK_IN)
        assert await flight.received() == [TRIP, "Tuesday"]
        speech = await call.hearing(within=2.0)
        await speech.heard(CHECK_IN)


async def test_r2_results_from_two_backends_ready_together_are_presented_together(
    delegation: Delegation,
) -> None:
    """The flight and the hotel are both booked while the person asks about breakfast. They hear the
    answer first, then both bookings in one go."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.call() as call:
        flight, hotel = await trip(call, flights, hotels)
        async with call.speaking("Is breakfast included?", reply="Breakfast is included."):
            await flight.finish(FLIGHT_BOOKED)
            await hotel.finish(HOTEL_BOOKED)

        # results ready at the same moment have no order
        answer = "Breakfast is included."
        booked = (f"{FLIGHT_BOOKED} {HOTEL_BOOKED}", f"{HOTEL_BOOKED} {FLIGHT_BOOKED}")
        # both bookings are heard together, in the answer's reply or after it
        heard = await call.hear()
        if heard not in [f"{answer} {both}" for both in booked]:
            assert heard == answer
            assert await call.hear() in booked


async def test_a_result_from_one_backend_while_the_others_question_plays_is_heard_after_it(
    delegation: Delegation,
) -> None:
    """The flight is booked while the frontend is asking about the hotel. The question plays to its
    end, the booking is heard next, and the person can still answer."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.call() as call:
        flight, hotel = await trip(call, flights, hotels)
        await hotel.ask("Which day would you like to check in to your hotel in Lisbon?")
        speech = await call.hearing()
        await flight.finish(FLIGHT_BOOKED)

        await speech.heard("Which day would you like to check in to your hotel in Lisbon?")
        assert await call.hear() == FLIGHT_BOOKED
        await call.say("Tuesday", answers=hotel)
        assert await hotel.received() == [TRIP, "Tuesday"]


async def test_c4_a_change_for_one_backends_task_leaves_the_other_backend_working(
    delegation: Delegation,
) -> None:
    """The person changes the flight while a hotel is also being booked. Only the flight's backend
    hears of the change, and both bookings still finish."""
    flights, hotels = delegation.backend("flights", inbox="live"), delegation.backend("hotels")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.update("Searching flights to Lisbon.")
        assert await call.hear() == "Searching flights to Lisbon."
        await call.say("Book a hotel in Lisbon", starts=hotels)
        hotel = await hotels.task()

        await call.say("Make the flight Wednesday", changes=flight)
        assert await flight.received() == ["Book a flight to Lisbon", "Make the flight Wednesday"]
        assert await call.hear() == "Noted: Make the flight Wednesday"
        await flight.finish(FLIGHT_BOOKED)
        assert await call.hear() == FLIGHT_BOOKED
        assert await hotel.received(now=True) == ["Book a hotel in Lisbon"]
        await hotel.finish(HOTEL_BOOKED)
        assert await call.hear() == HOTEL_BOOKED


async def test_s2_canceling_one_backends_task_leaves_the_other_backend_working(
    delegation: Delegation,
) -> None:
    """The person cancels the flight of a trip with a flight and a hotel. They hear that it is
    cancelled, and the hotel is still booked."""
    flights, hotels = delegation.backend("flights"), delegation.backend("hotels")
    async with delegation.call() as call:
        flight, hotel = await trip(call, flights, hotels)
        await hotel.work(0.5)

        await call.say("Forget the flight", cancels=flight)
        await flight.reached("canceled")
        assert await call.hear() == CANCELLED
        await hotel.finish(HOTEL_BOOKED)
        assert await call.hear() == HOTEL_BOOKED
        assert await hotel.received() == [TRIP]


async def test_a_nested_backends_question_is_answered_through_the_middle_backend(
    delegation: Delegation,
) -> None:
    """The flights backend hands the payment to a payments backend, which needs to know the card.
    The person hears that question, and their answer reaches the payment through the flights
    backend."""
    payments = delegation.backend("payments")
    flights = delegation.backend("flights", calls=[payments])
    async with delegation.call() as call:
        flight, charge = await charged_flight(call, flights, payments)
        await charge.ask(CARD)
        assert await call.hear() == CARD

        await call.say("The card ending 42", answers=charge)
        assert await charge.received() == [FLIGHT_CHARGE, "The card ending 42"]
        await charge.finish("240 euros were charged to the card ending 42.")
        assert await call.hear() == "240 euros were charged to the card ending 42."
        assert await flight.received() == ["Book a flight to Lisbon", "The card ending 42"]


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_two_backends_using_a_shared_nested_backend_at_once_each_get_their_result(
    delegation: Delegation, inbox: Inbox
) -> None:
    """The flight and the hotel are paid through the same payments backend at the same time. The
    person hears both charges."""
    payments = delegation.backend("payments", inbox=inbox)
    flights = delegation.backend("flights", calls=[payments])
    hotels = delegation.backend("hotels", calls=[payments])
    charged = {
        FLIGHT_CHARGE: "240 euros were charged for the flight.",
        "Charge 300 euros for the Lisbon hotel": "300 euros were charged for the hotel.",
    }
    async with delegation.call() as call:
        flight, hotel = await trip(call, flights, hotels)
        await flight.delegate(payments, FLIGHT_CHARGE)
        await hotel.delegate(payments, "Charge 300 euros for the Lisbon hotel")
        # a queue backend may take the second charge only once the first one's turn ended
        first = await payments.task()
        await first.work(1.0)
        await first.finish(charged[first.messages[0]])
        second = await payments.task()
        await second.finish(charged[second.messages[0]])

        heard = {await call.hear(), await call.hear()}
        assert heard == set(charged.values())


async def test_a_nested_backends_failure_reaches_the_person(delegation: Delegation) -> None:
    """The payments backend behind the flights backend finds that the card was declined. The person
    hears that reason."""
    payments = delegation.backend("payments")
    flights = delegation.backend("flights", calls=[payments])
    async with delegation.call() as call:
        _, charge = await charged_flight(call, flights, payments)
        await charge.fail("The card ending 42 was declined.")

        await charge.reached("failed")
        assert "The card ending 42 was declined." in await call.hear()


async def test_canceling_the_top_task_cancels_its_nested_backends_task(
    delegation: Delegation,
) -> None:
    """The person cancels the flight while another backend is taking the payment for it. The payment
    stops too, and the frontend's model is told that the flight is cancelled."""
    payments = delegation.backend("payments")
    flights = delegation.backend("flights", calls=[payments])
    async with delegation.call() as call:
        flight, charge = await charged_flight(call, flights, payments)
        await charge.work(0.5)

        await call.say("Forget the flight", cancels=flight)
        await flight.reached("canceled")
        await charge.reached("canceled")
        await delegation.told(FRONTEND, CANCELLED)


async def test_a_backend_in_the_frontends_process_asks_and_returns_its_result_on_a_call(
    delegation: Delegation,
) -> None:
    """The flights backend runs inside the frontend's own process. On a call the person still hears
    its question, answers it and hears the booking."""
    flights = delegation.backend("flights", worker=FRONTEND)
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask(DEPART)
        assert await call.hear() == DEPART

        await call.say("Tuesday", answers=flight)
        assert await flight.received() == ["Book a flight to Lisbon", "Tuesday"]
        await flight.finish(FLIGHT_BOOKED)
        assert await call.hear() == FLIGHT_BOOKED
        await flight.reached("completed")


async def test_a_backend_in_the_frontends_process_asks_and_returns_its_result_in_text(
    delegation: Delegation,
) -> None:
    """The flights backend runs inside the frontend's own process. In a chat the person still reads
    its question, answers it and reads the booking."""
    flights = delegation.backend("flights", worker=FRONTEND)
    async with delegation.chat() as chat:
        await chat.send("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask(DEPART)
        assert await chat.read() == DEPART

        await chat.send("Tuesday", answers=flight)
        assert await flight.received() == ["Book a flight to Lisbon", "Tuesday"]
        await flight.finish(FLIGHT_BOOKED)
        assert await chat.read() == FLIGHT_BOOKED
        await flight.reached("completed")
