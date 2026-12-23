from __future__ import annotations

import datetime
import hashlib
import re
from dataclasses import dataclass

AIRLINES = ("Skyline", "Northwind", "Bluejet")
HOTELS = ("The {} Grand", "Casa {}", "{} Harbor Inn", "Hotel Aurora", "The Lantern House")
CARDS = {"visa": "the Visa ending 4242", "amex": "the Amex ending 1005"}


class PaymentMissing(Exception):
    """No unused charge with that code covers the booking."""


def seed(*parts: object) -> int:
    """The same number for the same trip, so any city and date has fares and rooms."""
    text = "|".join(str(p).strip().lower() for p in parts)
    return int.from_bytes(hashlib.blake2s(text.encode(), digest_size=4).digest(), "big")


def spoken(when: datetime.date | datetime.datetime) -> str:
    if isinstance(when, datetime.datetime):
        return f"{when:%A, %B %d at %H:%M}"
    return f"{when:%A, %B %d}"


@dataclass(frozen=True)
class Flight:
    airline: str
    number: int
    out: datetime.datetime
    back: datetime.datetime
    fare: int
    """Per traveler, round trip, in dollars."""

    @property
    def id(self) -> str:
        return f"{self.airline[:2].upper()}{self.number}"


@dataclass(frozen=True)
class Hotel:
    name: str
    stars: int
    nightly: int


@dataclass
class Travel:
    """The systems the three desks share. Fares, rooms and payment codes are computed, not
    stored, so the desks agree even when each runs in its own job process."""

    @staticmethod
    def today() -> datetime.date:
        return datetime.date.today()

    def search_flights(
        self, origin: str, destination: str, leave: datetime.date, back: datetime.date
    ) -> list[Flight]:
        found: list[Flight] = []
        for airline in AIRLINES:
            for slot, (first, spread) in enumerate(((6, 4), (13, 5))):
                n = seed(airline, origin, destination, leave, back, slot)
                found.append(
                    Flight(
                        airline=airline,
                        # each slot its own numbers, so one search never lists an id twice
                        number=100 + 450 * slot + n % 450,
                        out=datetime.datetime.combine(leave, datetime.time(first + n % spread)),
                        # the return leaves later in the day than the outbound, even on a day trip
                        back=datetime.datetime.combine(
                            back, datetime.time(first + spread + n // 7 % spread)
                        ),
                        fare=10 * (18 + n // 11 % 45),
                    )
                )
        return sorted(found, key=lambda f: f.fare)

    def search_hotels(self, city: str, check_in: datetime.date, nights: int) -> list[Hotel]:
        found: list[Hotel] = []
        for name in HOTELS:
            stay = [check_in + datetime.timedelta(days=night) for night in range(nights)]
            if any(seed(name, city, night) % 4 == 0 for night in stay):
                continue  # full one of those nights
            n = seed(name, city, check_in)
            found.append(Hotel(name.format(city.title()), 3 + n % 3, 10 * (9 + n // 5 % 26)))
        return sorted(found, key=lambda h: h.nightly)

    @staticmethod
    def quote(amount: int) -> str:
        """A quote code that proves a total a search computed: `QUOTE-<amount>-<check>`."""
        return f"QUOTE-{amount}-{seed('quote', amount) % 10000:04d}"

    def quoted(self, code: str) -> int:
        """The total a quote code stands for; no model writes an amount to charge."""
        match = re.fullmatch(r"QUOTE-(\d+)-\d{4}", code.strip().upper())
        if match is None or self.quote(int(match[1])) != match[0]:
            raise ValueError("no search wrote that quote code; send the one the desk's search gave")
        return int(match[1])

    @staticmethod
    def charge(amount: int, card: str) -> str:
        """A payment code that proves its amount and card: `PAY-<amount>-<check>`."""
        return f"PAY-{amount}-{seed(amount, card) % 10000:04d}"

    def redeem(self, code: str, amount: int) -> None:
        if code.strip().upper() not in {self.charge(amount, card) for card in CARDS}:
            raise PaymentMissing


travel = Travel()
