"""Binary parser for the core Nasdaq TotalView-ITCH 5.0 messages."""

from __future__ import annotations

import struct
from collections.abc import Iterator
from typing import BinaryIO

from .messages import (
    AddOrder,
    ITCHMessage,
    MessageHeader,
    OrderCancel,
    OrderDelete,
    OrderExecuted,
    OrderExecutedWithPrice,
    OrderReplace,
    Trade,
    UnknownMessage,
)


class ITCHParseError(ValueError):
    """Raised when a framed ITCH message is incomplete or malformed."""


MESSAGE_LENGTHS = {
    "A": 36,
    "F": 40,
    "E": 31,
    "C": 36,
    "X": 23,
    "D": 19,
    "U": 35,
    "P": 44,
}


def _ascii(raw: bytes) -> str:
    return raw.decode("ascii").rstrip()


def _header(payload: bytes) -> MessageHeader:
    return MessageHeader(
        message_type=chr(payload[0]),
        stock_locate=int.from_bytes(payload[1:3], "big"),
        tracking_number=int.from_bytes(payload[3:5], "big"),
        timestamp=int.from_bytes(payload[5:11], "big"),
    )


def _require_length(message_type: str, payload: bytes) -> None:
    expected = MESSAGE_LENGTHS[message_type]
    if len(payload) != expected:
        raise ITCHParseError(
            f"message {message_type!r} has {len(payload)} bytes; expected {expected}"
        )


def parse_message(payload: bytes) -> ITCHMessage:
    """Decode one unframed ITCH payload.

    Message types outside the initial project scope are returned as
    :class:`UnknownMessage`, allowing a full feed to be traversed without
    pretending that every administrative message affects the order book.
    """

    if not payload:
        raise ITCHParseError("empty ITCH payload")

    try:
        message_type = chr(payload[0])
    except ValueError as exc:
        raise ITCHParseError("message type is not a valid byte") from exc

    if message_type not in MESSAGE_LENGTHS:
        return UnknownMessage(message_type=message_type, raw=payload)

    _require_length(message_type, payload)
    header = _header(payload)

    if message_type in {"A", "F"}:
        attribution = _ascii(payload[36:40]) if message_type == "F" else None
        return AddOrder(
            header=header,
            order_reference=int.from_bytes(payload[11:19], "big"),
            side=chr(payload[19]),
            shares=int.from_bytes(payload[20:24], "big"),
            stock=_ascii(payload[24:32]),
            price=int.from_bytes(payload[32:36], "big"),
            attribution=attribution,
        )

    if message_type == "E":
        return OrderExecuted(
            header=header,
            order_reference=int.from_bytes(payload[11:19], "big"),
            executed_shares=int.from_bytes(payload[19:23], "big"),
            match_number=int.from_bytes(payload[23:31], "big"),
        )

    if message_type == "C":
        return OrderExecutedWithPrice(
            header=header,
            order_reference=int.from_bytes(payload[11:19], "big"),
            executed_shares=int.from_bytes(payload[19:23], "big"),
            match_number=int.from_bytes(payload[23:31], "big"),
            printable=payload[31:32] == b"Y",
            execution_price=int.from_bytes(payload[32:36], "big"),
        )

    if message_type == "X":
        return OrderCancel(
            header=header,
            order_reference=int.from_bytes(payload[11:19], "big"),
            cancelled_shares=int.from_bytes(payload[19:23], "big"),
        )

    if message_type == "D":
        return OrderDelete(
            header=header,
            order_reference=int.from_bytes(payload[11:19], "big"),
        )

    if message_type == "U":
        return OrderReplace(
            header=header,
            original_order_reference=int.from_bytes(payload[11:19], "big"),
            new_order_reference=int.from_bytes(payload[19:27], "big"),
            shares=int.from_bytes(payload[27:31], "big"),
            price=int.from_bytes(payload[31:35], "big"),
        )

    if message_type == "P":
        return Trade(
            header=header,
            order_reference=int.from_bytes(payload[11:19], "big"),
            side=chr(payload[19]),
            shares=int.from_bytes(payload[20:24], "big"),
            stock=_ascii(payload[24:32]),
            price=int.from_bytes(payload[32:36], "big"),
            match_number=int.from_bytes(payload[36:44], "big"),
        )

    raise AssertionError(f"unhandled supported message type {message_type!r}")


def iter_length_prefixed(stream: BinaryIO) -> Iterator[ITCHMessage]:
    """Yield ITCH messages framed by a two-byte, big-endian payload length."""

    while True:
        prefix = stream.read(2)
        if prefix == b"":
            return
        if len(prefix) != 2:
            raise ITCHParseError("truncated two-byte message length")

        (length,) = struct.unpack(">H", prefix)
        if length == 0:
            raise ITCHParseError("zero-length ITCH message")

        payload = stream.read(length)
        if len(payload) != length:
            raise ITCHParseError(
                f"truncated ITCH payload: read {len(payload)} of {length} bytes"
            )
        yield parse_message(payload)

