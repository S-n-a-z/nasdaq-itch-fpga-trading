"""Typed representations of the ITCH messages used by the project."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MessageHeader:
    """Header shared by ITCH 5.0 messages.

    ``timestamp`` is the 48-bit nanosecond counter carried by the feed. It is
    preserved as an integer; it is not the Python processing time.
    """

    message_type: str
    stock_locate: int
    tracking_number: int
    timestamp: int


@dataclass(frozen=True, slots=True)
class AddOrder:
    header: MessageHeader
    order_reference: int
    side: str
    shares: int
    stock: str
    price: int
    attribution: str | None = None


@dataclass(frozen=True, slots=True)
class OrderExecuted:
    header: MessageHeader
    order_reference: int
    executed_shares: int
    match_number: int


@dataclass(frozen=True, slots=True)
class OrderExecutedWithPrice:
    header: MessageHeader
    order_reference: int
    executed_shares: int
    match_number: int
    printable: bool
    execution_price: int


@dataclass(frozen=True, slots=True)
class OrderCancel:
    header: MessageHeader
    order_reference: int
    cancelled_shares: int


@dataclass(frozen=True, slots=True)
class OrderDelete:
    header: MessageHeader
    order_reference: int


@dataclass(frozen=True, slots=True)
class OrderReplace:
    header: MessageHeader
    original_order_reference: int
    new_order_reference: int
    shares: int
    price: int


@dataclass(frozen=True, slots=True)
class Trade:
    header: MessageHeader
    order_reference: int
    side: str
    shares: int
    stock: str
    price: int
    match_number: int


@dataclass(frozen=True, slots=True)
class UnknownMessage:
    """An ITCH payload not yet needed by the order-book implementation."""

    message_type: str
    raw: bytes


ITCHMessage = (
    AddOrder
    | OrderExecuted
    | OrderExecutedWithPrice
    | OrderCancel
    | OrderDelete
    | OrderReplace
    | Trade
    | UnknownMessage
)

