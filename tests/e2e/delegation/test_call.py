"""Delegation on a call: the person talks to the frontend, which delegates to backends in their own
processes. Models and backend tools take real time. The models answer by the default rules in
`policy.py` unless the scenario overrides a reply. Case IDs are those of the delegation contract."""

import asyncio

import pytest

from . import FRONTEND, Call, Delegation
from .director import Backend, Inbox, Task

FRIDAY = "How many people for Friday?"
SATURDAY = "How many people for Saturday?"
FRIDAY_BOOKED = "Your table on Friday is booked."
SATURDAY_BOOKED = "Your table on Saturday is booked."
CANCELLED = "The task is cancelled; it has stopped."
GROUPED = pytest.mark.choice(
    "Q1: the frontend can merge related questions into one prompt; asking them one at a time is "
    "also allowed"
)

ENDED_ANSWER = pytest.mark.choice(
    "Q6: the answer to a withdrawn question does not silently start replacement work, but a call "
    "that names an ended task is new work; this scenario expects new work the model is told of"
)


async def two_dinner_requests(call: Call, restaurant: Backend) -> Task:
    """Ask one queue backend for dinner on Friday, then on Saturday, and return Friday's task. The
    backend takes one turn at a time: a message for one task reaches it once the other task's tool
    returned (asked or finished)."""
    await call.say("Book dinner on Friday", starts=restaurant)
    friday = await restaurant.task()
    await call.say("Book dinner on Saturday", starts=restaurant)
    return friday


async def test_a_backend_result_is_heard(delegation: Delegation) -> None:
    """The person asks for a flight and waits. They hear that it is booked."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.work(1.5)
        await flight.finish("Your flight to Lisbon is booked.")

        assert await call.hear() == "Your flight to Lisbon is booked."
        assert await flight.received() == ["Book a flight to Lisbon"]


async def test_a_live_backend_result_is_heard_after_its_tool_works_without_reporting(
    delegation: Delegation,
) -> None:
    """A live backend works on the flight and reports nothing on the way. The person still hears the
    booking once it is done."""
    flights = delegation.backend("flights", inbox="live")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.work(1.5)
        await flight.finish("Your flight to Lisbon is booked.")

        assert await call.hear() == "Your flight to Lisbon is booked."
        assert await flight.received() == ["Book a flight to Lisbon"]


async def test_two_tasks_at_once_on_one_live_backend_are_each_heard(delegation: Delegation) -> None:
    """One backend books a flight and a hotel at the same time. The person hears the progress and
    the result of each, and neither booking gets the other's request."""
    travel = delegation.backend("travel", inbox="live")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=travel)
        flight = await travel.task()
        # the tool reports and is released: the backend's model is free for the next request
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


async def test_two_tasks_on_one_live_backend_each_say_a_receipt_after_their_turn(
    delegation: Delegation,
) -> None:
    """The person pays for a flight and a hotel with one backend. They hear a receipt for each as it
    is charged, while the work goes on, and then that each is paid."""
    payments = delegation.backend("payments", inbox="live")
    async with delegation.call() as call:
        await call.say("Pay for the flight", starts=payments)
        flight = await payments.task()
        await flight.update("Authorizing the flight.")
        assert await call.hear() == "Authorizing the flight."
        # its tool was released by the report: the receipt is said after that turn ended
        await flight.say("Charged the flight, receipt 0498.")
        assert await call.hear() == "Charged the flight, receipt 0498."

        await call.say("Pay for the hotel", starts=payments)
        hotel = await payments.task()
        await hotel.update("Authorizing the hotel.")
        assert await call.hear() == "Authorizing the hotel."
        await hotel.say("Charged the hotel, receipt 1585.")
        assert await call.hear() == "Charged the hotel, receipt 1585."

        await flight.finish("The flight is paid.")
        assert await call.hear() == "The flight is paid."
        await hotel.finish("The hotel is paid.")
        assert await call.hear() == "The hotel is paid."


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_a_backends_second_update_is_heard(delegation: Delegation, inbox: Inbox) -> None:
    """The backend reports progress twice before the flight is booked. The person hears both
    reports, then the booking."""
    flights = delegation.backend("flights", inbox=inbox)
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.update("Searching flights to Lisbon.")
        assert await call.hear() == "Searching flights to Lisbon."

        await flight.update("Holding a seat on the morning flight.")
        assert await call.hear() == "Holding a seat on the morning flight."
        await flight.finish("Your flight to Lisbon is booked.")
        assert await call.hear() == "Your flight to Lisbon is booked."


async def test_a_live_backends_model_cannot_call_its_tool_on_the_step_answering_an_update(
    delegation: Delegation,
) -> None:
    """When a live backend reports progress, its own model tries to start the same work again. That
    is not allowed, so the flight is booked only once."""
    flights = delegation.backend("flights", inbox="live")
    # the backend's model calls its tool again to answer the tool's update
    delegation.override(
        "flights",
        {"call": "work", "arguments": {"request": "Book a flight to Lisbon"}},
        shown="Searching flights to Lisbon.",
    )
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.update("Searching flights to Lisbon.")
        assert await call.hear() == "Searching flights to Lisbon."
        assert [request.tool_choice for request in delegation.requests(flights)][1:2] == ["none"]

        await flight.finish("Your flight to Lisbon is booked.")
        assert await call.hear() == "Your flight to Lisbon is booked."
        assert len(flight.runs) == 1


@pytest.mark.parametrize("inbox", ["queue", "batch", "live"])
async def test_a_slow_backend_result_is_heard(delegation: Delegation, inbox: Inbox) -> None:
    """The flight takes several seconds to book, and nothing is reported on the way. The person
    still hears the booking, whichever way the backend takes its messages."""
    flights = delegation.backend("flights", inbox=inbox)
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.work(3.5)
        await flight.finish("Your flight to Lisbon is booked.")

        assert await call.hear() == "Your flight to Lisbon is booked."
        assert await flight.received() == ["Book a flight to Lisbon"]


@pytest.mark.parametrize(
    ("step", "words"),
    [
        ("ask", "Which day would you like to fly out?"),
        ("update", "Searching flights to Lisbon."),
        ("finish", "Your flight to Lisbon is booked."),
    ],
)
async def test_a_backend_event_during_the_acknowledgement_is_heard_after_it(
    delegation: Delegation, step: str, words: str
) -> None:
    """The backend asks, reports or finishes while the frontend is still saying "One moment." The
    person hears that to its end, then the backend's words."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        acknowledgement = await call.acknowledgement()
        await getattr(flight, step)(words)

        await acknowledgement.heard("One moment.")
        assert await call.hear() == words


async def test_a_task_asking_the_same_words_again_asks_a_new_question(
    delegation: Delegation,
) -> None:
    """The backend asks "How many people?", gets an answer and asks the same again. The person hears
    it a second time, and the new answer reaches the booking too."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        await call.say("Book dinner on Friday", starts=restaurant)
        friday = await restaurant.task()
        await friday.ask("How many people?")
        assert await call.hear() == "How many people?"
        await call.say("Six", answers=friday)
        assert await friday.received() == ["Book dinner on Friday", "Six"]

        await friday.ask("How many people?")
        assert await call.hear() == "How many people?"
        await call.say("Seven", answers=friday)
        assert await friday.received() == ["Book dinner on Friday", "Six", "Seven"]


async def test_a_question_presented_with_no_words_is_not_offered_again_without_limit(
    delegation: Delegation,
) -> None:
    """The frontend's model stays silent when it should ask the backend's question. It is asked one
    to three times in five seconds, not in an endless loop."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await call.acknowledgement()
        # from here on every reply of the frontend's model has no words
        delegation.override(FRONTEND, repeat=True)
        asked = len(delegation.requests(FRONTEND))
        await flight.ask("Which day would you like to fly out?")

        await asyncio.sleep(5.0)
        asked_again = len(delegation.requests(FRONTEND)) - asked
        assert 1 <= asked_again <= 3


@GROUPED
async def test_q1_two_tasks_questions_are_asked_together(delegation: Delegation) -> None:
    """One backend needs the number of people for Friday and for Saturday. The person hears both
    questions in one go and answers both in one sentence, which each booking gets."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        async with call.speaking("Is there parking?", reply="Yes, there is parking."):
            await friday.ask(FRIDAY)
            saturday = await restaurant.task()
            await saturday.ask(SATURDAY)

        assert await call.hear() == f"Yes, there is parking. {FRIDAY} {SATURDAY}"
        await call.say("Six Friday, four Saturday", answers=(friday, saturday))
        # the two answers reach the backend in either order, each once the other's turn ended
        await asyncio.gather(friday.finish(FRIDAY_BOOKED), saturday.finish(SATURDAY_BOOKED))
        assert await friday.received() == ["Book dinner on Friday", "Six Friday, four Saturday"]
        assert await saturday.received() == [
            "Book dinner on Saturday",
            "Six Friday, four Saturday",
        ]


@GROUPED
async def test_q1_an_answer_for_one_of_two_questions_leaves_the_other_pending(
    delegation: Delegation,
) -> None:
    """The person hears two questions and answers only Friday's. Friday is booked, and Saturday's
    booking gets nothing until the person answers it too."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        async with call.speaking("Is there parking?", reply="Yes, there is parking."):
            await friday.ask(FRIDAY)
            saturday = await restaurant.task()
            await saturday.ask(SATURDAY)
        assert await call.hear() == f"Yes, there is parking. {FRIDAY} {SATURDAY}"

        await call.say("Six for Friday", answers=friday)
        assert await friday.received() == ["Book dinner on Friday", "Six for Friday"]
        await friday.finish(FRIDAY_BOOKED)
        assert await call.hear() == FRIDAY_BOOKED
        assert await saturday.received(now=True) == ["Book dinner on Saturday"]
        await call.say("Four for Saturday", answers=saturday)
        assert await saturday.received() == ["Book dinner on Saturday", "Four for Saturday"]


@GROUPED
async def test_q1_at_most_two_questions_are_asked_before_the_person_speaks(
    delegation: Delegation,
) -> None:
    """One backend has three questions for the person. They hear two, and the third only after they
    have answered."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        await call.say("Book dinner on Sunday", starts=restaurant)
        async with call.speaking("Is there parking?", reply="Yes, there is parking."):
            await friday.ask(FRIDAY)
            saturday = await restaurant.task()
            await saturday.ask(SATURDAY)
            sunday = await restaurant.task()
            await sunday.ask("How many people for Sunday?")

        assert await call.hear() == f"Yes, there is parking. {FRIDAY} {SATURDAY}"
        # the third question waits for the person's next turn
        await call.hears_nothing(3.0)
        await call.say("Six Friday, four Saturday", answers=(friday, saturday))
        assert await call.hear() == "How many people for Sunday?"


@GROUPED
async def test_six_for_both_answers_both_questions(delegation: Delegation) -> None:
    """The person is asked how many people come on Friday and on Saturday, and says "Six for both".
    Both bookings get the answer."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        async with call.speaking("Is there parking?", reply="Yes, there is parking."):
            await friday.ask(FRIDAY)
            saturday = await restaurant.task()
            await saturday.ask(SATURDAY)
        assert await call.hear() == f"Yes, there is parking. {FRIDAY} {SATURDAY}"

        await call.say("Six for both", answers=(friday, saturday))
        # the two answers reach the backend in either order, each once the other's turn ended
        await asyncio.gather(friday.finish(FRIDAY_BOOKED), saturday.finish(SATURDAY_BOOKED))
        assert await friday.received() == ["Book dinner on Friday", "Six for both"]
        assert await saturday.received() == ["Book dinner on Saturday", "Six for both"]


async def test_q2_a_side_question_does_not_close_a_pending_question(delegation: Delegation) -> None:
    """Asked for the day of the flight, the person first asks about breakfast. They get that answer,
    and their "Tuesday" afterwards still reaches the flight."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask("Which day would you like to fly out?")
        assert await call.hear() == "Which day would you like to fly out?"

        await call.say("Is breakfast included?", reply="Breakfast is included.")
        assert await call.hear() == "Breakfast is included."
        assert await flight.received(now=True) == ["Book a flight to Lisbon"]
        await call.say("Tuesday", answers=flight)
        assert await flight.received() == ["Book a flight to Lisbon", "Tuesday"]


@GROUPED
async def test_q3_a_bare_six_with_two_open_questions_is_clarified(delegation: Delegation) -> None:
    """Two bookings wait for a number of people, and the person says only "Six". The frontend asks
    which day they mean, and neither booking gets the number."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        async with call.speaking("Is there parking?", reply="Yes, there is parking."):
            await friday.ask(FRIDAY)
            saturday = await restaurant.task()
            await saturday.ask(SATURDAY)
        assert await call.hear() == f"Yes, there is parking. {FRIDAY} {SATURDAY}"

        await call.say("Six", unclear=True, reply="For Friday or Saturday?")
        assert await call.hear() == "For Friday or Saturday?"
        assert await friday.received(now=True) == ["Book dinner on Friday"]
        assert await saturday.received(now=True) == ["Book dinner on Saturday"]
        await call.say("Friday", answers=friday)
        assert await friday.received() == ["Book dinner on Friday", "Friday"]


async def test_q3_a_bare_yes_confirms_only_the_heard_read_back(delegation: Delegation) -> None:
    """The person says "Yes" to the summary of Friday's booking just as Saturday's comes in. Only
    Friday is confirmed; Saturday's summary is heard next and needs its own yes."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        await friday.ask("A table for six on Friday at seven, is that right?")
        assert await call.hear() == "A table for six on Friday at seven, is that right?"
        saturday = await restaurant.task()

        async with call.speaking("Yes", answers=friday):
            await saturday.ask("A table for four on Saturday at eight, is that right?")
        assert await friday.received() == ["Book dinner on Friday", "Yes"]
        assert await saturday.received(now=True) == ["Book dinner on Saturday"]
        assert await call.hear() == "A table for four on Saturday at eight, is that right?"
        await friday.finish(FRIDAY_BOOKED)
        assert await call.hear() == FRIDAY_BOOKED
        await call.say("Yes, that's right", answers=saturday)
        assert await saturday.received() == ["Book dinner on Saturday", "Yes, that's right"]


async def test_q5_another_tasks_question_is_not_held_for_the_answered_tasks_follow_up(
    delegation: Delegation,
) -> None:
    """Saturday's question comes in while the person answers Friday's. They hear it within two
    seconds, not after a wait for Friday's next question."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        await friday.ask(FRIDAY)
        assert await call.hear() == FRIDAY
        saturday = await restaurant.task()

        async with call.speaking("Six", answers=friday):
            await saturday.ask(SATURDAY)
        assert await friday.received() == ["Book dinner on Friday", "Six"]
        speech = await call.hearing(within=2.0)
        await speech.heard(SATURDAY)


async def test_q6_canceling_a_task_with_an_open_question_stops_it(delegation: Delegation) -> None:
    """Asked for a day, the person cancels the flight instead. They hear that it is cancelled, and
    the question does not come back."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask("Which day would you like to fly out?")
        assert await call.hear() == "Which day would you like to fly out?"

        await call.say("Forget the flight", cancels=flight)
        await flight.reached("canceled")
        assert await call.hear() == CANCELLED
        await call.hears_nothing(3.0)


@ENDED_ANSWER
async def test_q6_an_answer_to_a_canceled_tasks_question_is_new_work(
    delegation: Delegation,
) -> None:
    """The person cancels the flight, then still answers its question. The answer starts a new task,
    the cancelled one gets nothing, and the frontend's model is told why."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask("Which day would you like to fly out?")
        assert await call.hear() == "Which day would you like to fly out?"
        await call.say("Forget the flight", cancels=flight)
        await flight.reached("canceled")
        assert await call.hear() == CANCELLED

        await call.say("Tuesday", answers=flight)
        assert await (await flights.task()).received(now=True) == ["Tuesday"]
        # what the frontend's model has to explain from
        await delegation.told(FRONTEND, f'as new work, because task "{flight.id}" has ended')
        assert await flight.received(now=True) == ["Book a flight to Lisbon"]


@ENDED_ANSWER
@pytest.mark.parametrize("inbox", ["queue", "live"])
async def test_q6_an_answer_to_a_completed_tasks_question_is_new_work(
    delegation: Delegation, inbox: Inbox
) -> None:
    """Asked for a day, the person asks which days have seats, and the backend's reply to that ends
    the task. Their "Tuesday" then starts a new task, and the frontend's model is told why."""
    flights = delegation.backend("flights", inbox=inbox)
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask("Which day would you like to fly out?")
        assert await call.hear() == "Which day would you like to fly out?"
        # the side question goes to the task, whose backend completes it with the side answer
        await call.say("Which days have seats?", changes=flight)
        await flight.finish("Tuesday and Friday have seats.")
        assert await call.hear() == "Tuesday and Friday have seats."

        await call.say("Tuesday", answers=flight)
        assert await (await flights.task()).received(now=True) == ["Tuesday"]
        # what the frontend's model has to explain from
        await delegation.told(FRONTEND, f'as new work, because task "{flight.id}" has ended')
        assert await flight.received(now=True) == [
            "Book a flight to Lisbon",
            "Which days have seats?",
        ]


async def test_q6_an_answer_held_when_its_task_was_canceled_is_told_only_as_the_cancel(
    delegation: Delegation,
) -> None:
    """The person cancels the flight and then answers its question before the backend has reacted.
    They hear only that the flight is cancelled, and the answer starts nothing."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask("Which day would you like to fly out?")
        assert await call.hear() == "Which day would you like to fly out?"

        # the cancel is on its way to a hung backend when the person answers the open question
        delegation.pause(flights)
        await call.say("Forget the flight", cancels=flight)
        await asyncio.sleep(1.0)  # the model's cancel call leaves before the next words cut it off
        await call.say("Tuesday", answers=flight)
        delegation.resume(flights)
        await flight.reached("canceled")

        assert await call.hear() == CANCELLED
        await call.hears_nothing(3.0)
        assert await flight.received(now=True) == ["Book a flight to Lisbon"]
        assert list(flights.tasks.values()) == [flight]


async def test_q7_a_cut_off_question_is_asked_again(delegation: Delegation) -> None:
    """The person talks over the backend's question to ask about breakfast. They hear that answer
    and the question once more, and can then answer it."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask("Which day would you like to fly out to Lisbon?")

        speech = await call.hearing()
        await speech.heard("Which day")
        await call.say("Is breakfast included?", reply="Breakfast is included.")
        assert await call.hear() == (
            "Breakfast is included. Which day would you like to fly out to Lisbon?"
        )

        await call.say("Tuesday", answers=flight)
        assert await flight.received() == ["Book a flight to Lisbon", "Tuesday"]


async def test_q7_a_cut_off_pair_asks_again_only_the_unheard_question(
    delegation: Delegation,
) -> None:
    """Asked about Friday and Saturday in one go, the person answers Friday's question before they
    have heard Saturday's. Only Saturday's is asked again."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        async with call.speaking("Is there parking?", reply="Yes, there is parking."):
            await friday.ask(FRIDAY)
            saturday = await restaurant.task()
            await saturday.ask(SATURDAY)

        speech = await call.hearing()
        await speech.heard(f"Yes, there is parking. {FRIDAY}")
        await call.say("Six for Friday", answers=friday)
        assert await friday.received() == ["Book dinner on Friday", "Six for Friday"]
        assert await call.hear() == SATURDAY


async def test_an_answer_before_the_question_finished_playing_reaches_its_task(
    delegation: Delegation,
) -> None:
    """The person says "Tuesday" before the question has ended. The flight still gets the answer and
    is booked."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.ask("Which day would you like to fly out to Lisbon?")

        speech = await call.hearing()
        await speech.heard("Which day would you like to fly out")
        await call.say("Tuesday", answers=flight)
        assert await flight.received() == ["Book a flight to Lisbon", "Tuesday"]
        await flight.finish("Your Tuesday flight to Lisbon is booked.")
        assert await call.hear() == "Your Tuesday flight to Lisbon is booked."


async def test_an_answer_reaches_the_asked_task_while_another_tasks_question_waits(
    delegation: Delegation,
) -> None:
    """Saturday's question comes in while Friday's is being asked, and the person says "Six". Friday
    gets the six, and Saturday's question is asked next."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        await friday.ask(FRIDAY)
        speech = await call.hearing()
        saturday = await restaurant.task()
        await saturday.ask(SATURDAY)
        await speech.heard(FRIDAY)

        await call.say("Six", answers=friday)
        assert await friday.received() == ["Book dinner on Friday", "Six"]
        assert await saturday.received(now=True) == ["Book dinner on Saturday"]
        assert await call.hear() == SATURDAY
        await friday.finish(FRIDAY_BOOKED)
        assert await call.hear() == FRIDAY_BOOKED
        await call.say("Four", answers=saturday)
        assert await saturday.received() == ["Book dinner on Saturday", "Four"]


async def test_c1_a_change_reaches_the_running_task(delegation: Delegation) -> None:
    """The person says "Make it Saturday" while the backend is looking for a table on Friday. The
    same booking takes the change and ends with a table on Saturday."""
    restaurant = delegation.backend("restaurant", inbox="live")
    async with delegation.call() as call:
        await call.say("Find a table on Friday for six", starts=restaurant)
        table = await restaurant.task()
        # the tool reports and is released: the backend's model is free when the change arrives
        await table.update("Looking for a table on Friday.")
        assert await call.hear() == "Looking for a table on Friday."

        await call.say("Make it Saturday", changes=table)
        assert await table.received() == ["Find a table on Friday for six", "Make it Saturday"]
        # the backend's reply to the change is progress of the task it joined
        assert await call.hear() == "Noted: Make it Saturday"
        await table.finish("Your table for six on Saturday is booked.")
        assert await call.hear() == "Your table for six on Saturday is booked."
        assert list(restaurant.tasks.values()) == [table]


async def test_c1_a_change_taken_before_the_tasks_first_result_decides_how_the_task_ends(
    delegation: Delegation,
) -> None:
    """The person changes Friday to Saturday before the backend has said anything. The next booking
    they hear of is the table on Saturday, not one on Friday."""
    restaurant = delegation.backend("restaurant", inbox="live")
    async with delegation.call() as call:
        await call.say("Find a table on Friday for six", starts=restaurant)
        table = await restaurant.task()
        # the tool reports nothing: the backend's model is still in it when the change arrives
        await call.say("Make it Saturday", changes=table)
        assert await table.received() == ["Find a table on Friday for six", "Make it Saturday"]
        # the change overtook the Friday turn: its answer is not heard
        await table.finish("Your table for six on Friday is booked.")
        await table.finish("Your table for six on Saturday is booked.")
        assert await call.hear() == "Your table for six on Saturday is booked."
        await table.reached("completed")
        assert list(restaurant.tasks.values()) == [table]


async def test_c1_a_change_to_a_queue_backend_is_the_tasks_next_turn(
    delegation: Delegation,
) -> None:
    """The person changes Friday to Saturday on a backend that does one thing at a time. The change
    waits until the work for Friday ends, and the next booking they hear of is on Saturday."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        await call.say("Find a table on Friday for six", starts=restaurant)
        table = await restaurant.task()
        await table.update("Looking for a table on Friday.")
        assert await call.hear() == "Looking for a table on Friday."

        await call.say("Make it Saturday", changes=table)
        # the change waits for the Friday turn, whose answer it overtakes
        await table.queued()
        await table.finish("Your table for six on Friday is booked.")
        assert await table.received() == ["Find a table on Friday for six", "Make it Saturday"]
        await table.finish("Your table for six on Saturday is booked.")
        assert await call.hear() == "Your table for six on Saturday is booked."
        await table.reached("completed")
        assert list(restaurant.tasks.values()) == [table]


async def test_c2_a_change_that_answers_an_open_question_continues_its_task(
    delegation: Delegation,
) -> None:
    """Offered Friday at seven or at nine, the person says "Actually Saturday". The same booking
    gets those words and ends with a table on Saturday."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        await call.say("Find a table on Friday", starts=restaurant)
        table = await restaurant.task()
        await table.ask("Friday at seven or at nine?")
        assert await call.hear() == "Friday at seven or at nine?"

        await call.say("Actually Saturday", answers=table)
        assert await table.received() == ["Find a table on Friday", "Actually Saturday"]
        await table.finish("Your table on Saturday is booked.")
        assert await call.hear() == "Your table on Saturday is booked."
        assert list(restaurant.tasks.values()) == [table]


@pytest.mark.parametrize("wait_for_update", [False, True], ids=["immediate", "after-progress"])
async def test_c3_a_correction_after_the_answer_was_sent_reaches_its_task(
    delegation: Delegation, wait_for_update: bool
) -> None:
    """The person says "Six" and, once the backend has it, corrects it to seven. The same booking
    gets the correction, also when it reported progress in between."""
    restaurant = delegation.backend("restaurant", inbox="live")
    async with delegation.call() as call:
        await call.say("Find a table on Friday", starts=restaurant)
        table = await restaurant.task()
        await table.ask("How many people?")
        assert await call.hear() == "How many people?"
        await call.say("Six", answers=table)
        assert await table.received() == ["Find a table on Friday", "Six"]
        if wait_for_update:
            # words the session forwards by itself are only acknowledged
            await call.acknowledgement()
            await table.update("Looking for a table for six.")
            assert await call.hear() == "Looking for a table for six."

        await call.say("Sorry, seven", changes=table)
        assert await table.received() == ["Find a table on Friday", "Six", "Sorry, seven"]
        assert list(restaurant.tasks.values()) == [table]


async def test_c4_a_change_for_one_task_reaches_only_that_task(delegation: Delegation) -> None:
    """Two dinners are being booked, and the person changes the number of people for Friday.
    Friday's booking gets the change and Saturday's does not."""
    restaurant = delegation.backend("restaurant", inbox="live")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        await friday.update("Looking for a table on Friday.")
        assert await call.hear() == "Looking for a table on Friday."
        saturday = await restaurant.task()
        await saturday.update("Looking for a table on Saturday.")
        assert await call.hear() == "Looking for a table on Saturday."

        await call.say("Seven people for Friday", changes=friday)
        assert await friday.received() == ["Book dinner on Friday", "Seven people for Friday"]
        assert await call.hear() == "Noted: Seven people for Friday"
        await friday.finish("Your table for seven on Friday is booked.")
        assert await call.hear() == "Your table for seven on Friday is booked."
        assert await saturday.received(now=True) == ["Book dinner on Saturday"]


async def test_c4_a_change_for_both_tasks_reaches_each(delegation: Delegation) -> None:
    """Two dinners are being booked, and the person says "Seven for both". Each booking gets the
    change."""
    restaurant = delegation.backend("restaurant", inbox="live")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        await friday.update("Looking for a table on Friday.")
        assert await call.hear() == "Looking for a table on Friday."
        saturday = await restaurant.task()
        await saturday.update("Looking for a table on Saturday.")
        assert await call.hear() == "Looking for a table on Saturday."

        await call.say("Seven for both", changes=(friday, saturday))
        assert await friday.received() == ["Book dinner on Friday", "Seven for both"]
        assert await saturday.received() == ["Book dinner on Saturday", "Seven for both"]


async def test_r1_a_result_waits_for_the_person_to_finish_speaking(delegation: Delegation) -> None:
    """The flight is booked while the person is asking about breakfast. The frontend does not talk
    over them, and they hear both the answer and the booking."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.work(1.0)

        async with call.speaking("Is breakfast included?", reply="Breakfast is included."):
            await flight.finish("Your flight to Lisbon is booked.")
        # the booking is heard in the answer's reply or after it
        answer = "Breakfast is included."
        booked = "Your flight to Lisbon is booked."
        heard = await call.hear()
        if heard != f"{answer} {booked}":
            assert {heard, await call.hear()} == {answer, booked}
        assert call.talked_over() == []


async def test_r1_the_reply_to_a_turn_knows_the_result_that_arrived_before_it(
    delegation: Delegation,
) -> None:
    """The flight is booked while the frontend is talking about breakfast, and the person cuts in to
    ask about the flight. They hear that it is booked, not that it is still being checked."""
    flights = delegation.backend("flights")
    breakfast = (
        "Breakfast is included every morning, from seven until half past ten, in the restaurant "
        "on the ground floor, and on Sundays it is served until noon."
    )
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await call.say("Is breakfast included?", reply=breakfast)
        speech = await call.hearing()
        # the result arrives while the frontend speaks, so it cannot be presented yet
        await flight.finish("Your flight to Lisbon is booked.")
        await flight.reached("completed")
        await speech.heard("from seven until half past ten")

        # a model that is shown the result says it
        delegation.override(
            FRONTEND, "Yes, it is booked.", shown="Your flight to Lisbon is booked."
        )
        await call.say("Is my flight booked?", reply="I'm still checking.")
        assert await call.hear() == "Yes, it is booked."


async def test_r1_the_reply_to_the_persons_turn_has_a_result_that_came_while_they_spoke(
    delegation: Delegation,
) -> None:
    """Friday's table is booked while the person is asking whether it is. The answer tells them so,
    and the booking is not announced a second time."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        await call.say("Book dinner on Friday", starts=restaurant)
        friday = await restaurant.task()
        await friday.work(1.0)

        # a model that is shown the result says it
        delegation.override(FRONTEND, FRIDAY_BOOKED, shown=FRIDAY_BOOKED)
        async with call.speaking("Is Friday booked?", reply="I'm still checking."):
            await friday.finish(FRIDAY_BOOKED)
        assert await call.hear() == FRIDAY_BOOKED
        await call.hears_nothing(3.0)
        assert await friday.received(now=True) == ["Book dinner on Friday"]
        assert list(restaurant.tasks.values()) == [friday]


async def test_r2_two_results_ready_together_are_presented_together(delegation: Delegation) -> None:
    """Two dinners are booked while the person asks about parking. They hear the answer first, then
    both bookings in one go."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        async with call.speaking("Is there parking?", reply="Yes, there is parking."):
            await friday.finish("Friday's table is booked.")
            saturday = await restaurant.task()
            await saturday.finish("Saturday's table is booked.")

        # both bookings are heard together, in the answer's reply or after it
        answer = "Yes, there is parking."
        booked = "Friday's table is booked. Saturday's table is booked."
        heard = await call.hear()
        if heard != f"{answer} {booked}":
            assert (heard, await call.hear()) == (answer, booked)


async def test_r2_a_result_arriving_while_another_plays_is_presented_next(
    delegation: Delegation,
) -> None:
    """Saturday's table is booked while the person is hearing about Friday's. Friday's news plays to
    its end, and Saturday's follows."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        await friday.finish("Your table for Friday evening is booked.")
        speech = await call.hearing()
        saturday = await restaurant.task()
        await saturday.finish("Saturday's table is booked.")

        await speech.heard("Your table for Friday evening is booked.")
        assert await call.hear() == "Saturday's table is booked."


async def test_r3_a_cut_off_result_is_not_replayed_whole(delegation: Delegation) -> None:
    """The person cuts in after the first words of a booking to ask when the flight leaves. The
    reply gives the time and the reference they missed, and the booking is not read out again."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.finish("Your flight to Lisbon is booked, reference ABC123.")

        speech = await call.hearing()
        await speech.heard("Your flight")
        # a model that is told what the person missed says only that
        delegation.override(
            FRONTEND,
            "It leaves at nine. The reference is ABC123.",
            shown='They heard up to: "Your',
        )
        await call.say("What time does it leave?", reply="It leaves at nine.")
        assert await call.hear() == "It leaves at nine. The reference is ABC123."
        await call.hears_nothing(3.0)


async def test_r3_a_result_cut_off_before_its_first_word_is_still_heard(
    delegation: Delegation,
) -> None:
    """The person asks about breakfast just before the news of their booking starts to play. They
    hear the answer and the booking in one reply, and the booking only once."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.finish("Your flight to Lisbon is booked.")

        # the frontend's model is presenting the result, and none of it has played
        await delegation.told(FRONTEND, "Your flight to Lisbon is booked.")
        await call.say("Is breakfast included?", reply="Breakfast is included.")
        assert await call.hear() == "Breakfast is included. Your flight to Lisbon is booked."
        await call.hears_nothing(3.0)


async def test_r4_a_backend_keeps_working_after_the_call_ends(delegation: Delegation) -> None:
    """The person hangs up while the flight is being booked. The backend finishes the booking
    anyway."""
    flights = delegation.backend("flights")
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await flight.work(0.5)

    await flight.work(1.0)
    await flight.finish("Your flight to Lisbon is booked.")
    await flight.reached("completed")


async def test_a_result_arriving_while_a_question_plays_is_heard_after_it(
    delegation: Delegation,
) -> None:
    """Saturday's table is booked while the frontend is asking about Friday. The question plays to
    its end, the booking is heard next, and the person can still answer."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        await friday.ask("How many people for dinner on Friday evening?")
        speech = await call.hearing()
        saturday = await restaurant.task()
        await saturday.finish("Saturday's table is booked.")

        await speech.heard("How many people for dinner on Friday evening?")
        assert await call.hear() == "Saturday's table is booked."
        await call.say("Six", answers=friday)
        assert await friday.received() == ["Book dinner on Friday", "Six"]


async def test_s1_cutting_off_a_progress_note_leaves_the_work_running(
    delegation: Delegation,
) -> None:
    """The person talks over a progress report to ask about parking. They hear the answer, and the
    table is still booked."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        await call.say("Find a table on Friday", starts=restaurant)
        table = await restaurant.task()
        await table.update("I'm checking availability for Friday evening.")

        speech = await call.hearing()
        await speech.heard("I'm checking")
        await call.say("Do they have parking?", reply="Yes, they have parking.")
        assert await call.hear() == "Yes, they have parking."
        await table.finish("Your table on Friday is booked.")
        assert await call.hear() == "Your table on Friday is booked."
        assert await table.received() == ["Find a table on Friday"]
        assert await table.state() != "canceled"


async def test_s2_canceling_one_task_leaves_the_other_running(delegation: Delegation) -> None:
    """The person cancels Saturday's dinner while Friday's waits for an answer. Saturday stops, and
    their answer still reaches Friday's booking."""
    restaurant = delegation.backend("restaurant")
    async with delegation.call() as call:
        friday = await two_dinner_requests(call, restaurant)
        await friday.ask(FRIDAY)
        assert await call.hear() == FRIDAY
        saturday = await restaurant.task()

        await call.say("Forget Saturday", cancels=saturday)
        await saturday.reached("canceled")
        await delegation.told(FRONTEND, CANCELLED)
        # the canceled task's business step returns; its turn then ends and frees the backend
        await saturday.finish("Saturday's table is booked.")
        await call.say("Six", answers=friday)
        assert await friday.received() == ["Book dinner on Friday", "Six"]
        assert await friday.state() != "canceled"


async def test_s2_a_result_after_a_confirmed_cancel_is_not_presented(
    delegation: Delegation,
) -> None:
    """The person cancels the flight, but the backend cannot stop and books it anyway. They hear
    that it is cancelled and nothing of a booking."""
    flights = delegation.backend("flights", finishes_when_cancelled=True)
    async with delegation.call() as call:
        await call.say("Book a flight to Lisbon", starts=flights)
        flight = await flights.task()
        await call.acknowledgement()
        await flight.work(0.5)

        await call.say("Forget the flight", cancels=flight)
        await flight.reached("canceled")
        await flight.finish("Your flight to Lisbon is booked.")
        assert await call.hear() == CANCELLED
        await call.hears_nothing(3.0)
