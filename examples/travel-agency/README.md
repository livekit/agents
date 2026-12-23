# Getaway

The front desk of Getaway, a travel agency, on the phone and by text, with three desks behind it: flights, hotels and payments. The front desk hands each request to the desk it is about and keeps talking while the desks work; the flight and hotel desks charge through the payments desk, which asks the traveler before it charges anything.

| File | Agent or partition | What |
| --- | --- | --- |
| `frontend_agent.py` | `getaway` | The front desk: talks to the traveler on the phone and by text (the `frontend` endpoint). Its tools are the flight desk and the hotel desk; it holds no fares or rooms of its own. |
| `flights_backend_agent.py` | partition `flights` | The flight desk, reached over A2A: searches round-trip fares, asks for what the traveler has not said, charges the chosen fare through payments and books it. |
| `hotels_backend_agent.py` | partition `hotels` | The hotel desk, reached over A2A: searches rooms, asks for what the traveler has not said, charges the chosen stay through payments and books it. |
| `payments_backend_agent.py` | partition `payments` | The payments desk, reached over A2A by the other two desks: asks which card, reads the charge back and charges it. |
| `travel.py` | | The agency's systems: fares, rooms, quote codes and payment codes, computed rather than stored so every desk agrees. |
| `main.py` | | The one entrypoint: one worker for all four handlers, keeping threads in AgentDB on LiveKit Cloud and in local SQLite on any other server. |
| `chat.py` | | A terminal chat with the front desk's text door that prints every update of every task. |

## What the pattern is made of

- **Several `live` desks behind one front desk.** `RemoteAgent(flights_backend_agent.text, name="flights")` and `RemoteAgent(hotels_backend_agent.text, name="hotels")` are two tools of the front desk, so both desks can work, and ask, at once. Every desk and the front desk's text door use `inbox="live"`: a desk's progress or question releases the turn, and the traveler's next message runs while the desks still work.
- **A chain, flights and hotels to payments.** The flight desk and the hotel desk each have `RemoteAgent(payments_backend_agent.text).as_tool()`. A question the payments desk asks reaches the traveler through the desk that called it, and the traveler's answer goes back the same way.
- **A quote code, so no model writes an amount to charge.** Each search result carries a quote code (`QUOTE-<amount>-<check>`) that `travel.py` computes from the total. The `charge` tool takes that code, not an amount, and its `Quote` type refuses any code no search wrote. The payment code `charge` returns (`PAY-<amount>-<check>`) is what `book_flight` and `book_hotel` need, and they refuse one that does not cover the booking.
- **The traveler's yes before a charge, through `needs_approval`.** `charge` is `needs_approval=read_back`: the read-back first asks which card when the call names none, then reads the amount, what it pays for and the card back for a yes. The card the traveler picked is persisted and named in the desk's instructions, so the trip's next charge passes it as an argument: a yes covers the call's arguments, so it covers the card. The receipt reaches the traveler as written through `ctx.say()`.
- **A call and text on one thread.** The phone and the text door run agents of one name, `front_desk`. Set `GETAWAY_TEXT_PARTITION=default` and the text door uses the call's partition, so a message on the call's thread continues the conversation the call had; by default the text door keeps its own `frontend` partition.

See [storage and conversation state](../README.md#storage-and-conversation-state) for the shared persistence, partition and binding setup.

## Run

Every model runs on LiveKit Inference. With the environment of [`../README.md`](../README.md), from this directory:

```sh
lk agent dev
```

To write to the front desk, run `chat.py` from this directory in a second terminal. It reads `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` from the environment or `.env`:

```sh
uv run python chat.py            # a new thread
uv run python chat.py AT_...     # continue a thread
```

Each message is its own task, watched in the background, so you can send the next one while earlier tasks still stream. `/cancel <task id>` cancels a task and `/quit` leaves.

In a conversation, try: a round trip from Paris to Lisbon for two, next Friday to Sunday; a hotel there for the same nights; then pick a fare and a room and approve each charge.
