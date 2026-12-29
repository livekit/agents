"""In-memory fictional customer support data store for Northstar Cloud Support.

All accounts, invoices, and orders are synthetic demo fixtures with no real
customer data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


def _normalize_order_id(order_id: str) -> str:
    cleaned = re.sub(r"[\s_-]+", "", order_id.strip().upper())
    match = re.fullmatch(r"([A-Z]+)(\d+)", cleaned)
    if match:
        return f"{match.group(1)}-{match.group(2)}"
    return order_id.strip().upper()


@dataclass
class OrderRecord:
    """Single billing charge or order."""

    order_id: str
    email: str
    item: str
    amount_usd: str
    charged_date: str
    status: str  # "paid", "duplicate_charge", "refunded"
    refundable: bool


@dataclass
class AccountRecord:
    """Customer subscription account."""

    email: str
    name: str
    plan: str
    renewal_date: str
    orders: list[str] = field(default_factory=list)


@dataclass
class SupportTicket:
    """Escalation ticket created during a call."""

    ticket_id: str
    email: str
    summary: str
    priority: str


class SupportDesk:
    """In-memory support desk for single-session demos."""

    def __init__(self) -> None:
        self.accounts: dict[str, AccountRecord] = {
            "alex.chen@example.com": AccountRecord(
                email="alex.chen@example.com",
                name="Alex Chen",
                plan="Pro Monthly ($29/month)",
                renewal_date="2027-01-15",
                orders=["ORD-1042", "ORD-1043"],
            ),
            "jordan.taylor@example.com": AccountRecord(
                email="jordan.taylor@example.com",
                name="Jordan Taylor",
                plan="Team Annual ($199/year)",
                renewal_date="2027-06-01",
                orders=["ORD-2019"],
            ),
        }
        self.orders: dict[str, OrderRecord] = {
            "ORD-1042": OrderRecord(
                order_id="ORD-1042",
                email="alex.chen@example.com",
                item="Pro Monthly Subscription",
                amount_usd="$29.00",
                charged_date="2026-12-28",
                status="paid",
                refundable=True,
            ),
            "ORD-1043": OrderRecord(
                order_id="ORD-1043",
                email="alex.chen@example.com",
                item="Pro Monthly Subscription (Duplicate)",
                amount_usd="$29.00",
                charged_date="2026-12-28",
                status="duplicate_charge",
                refundable=True,
            ),
            "ORD-2019": OrderRecord(
                order_id="ORD-2019",
                email="jordan.taylor@example.com",
                item="Team Annual Subscription",
                amount_usd="$199.00",
                charged_date="2026-06-01",
                status="paid",
                refundable=False,
            ),
        }
        self.tickets: list[SupportTicket] = []

    def lookup_account(self, email: str) -> AccountRecord | None:
        return self.accounts.get(email.strip().lower())

    def lookup_order(self, order_id: str) -> OrderRecord | None:
        return self.orders.get(_normalize_order_id(order_id))

    def refund_order(self, order_id: str, reason: str) -> tuple[bool, str]:
        del reason
        order = self.lookup_order(order_id)
        if order is None:
            return False, f"Order {order_id} was not found."
        if order.status == "refunded":
            return True, f"Order {order.order_id} for {order.amount_usd} is already refunded."
        if not order.refundable:
            return (
                False,
                f"Order {order.order_id} is outside the 30-day self-service refund window and requires a billing ticket.",
            )
        order.status = "refunded"
        order.refundable = False
        return (
            True,
            f"Refund of {order.amount_usd} for order {order.order_id} has been submitted. Funds return in 3 to 5 business days.",
        )

    def create_ticket(self, *, email: str, summary: str, priority: str = "normal") -> SupportTicket:
        normalized_priority = (
            priority.strip().lower()
            if priority.strip().lower() in {"low", "normal", "high"}
            else "normal"
        )
        ticket = SupportTicket(
            ticket_id=f"SUP-{3001 + len(self.tickets)}",
            email=email.strip().lower(),
            summary=summary.strip(),
            priority=normalized_priority,
        )
        self.tickets.append(ticket)
        return ticket
