"""Visible limit-order-book reconstruction from ITCH order events."""

from __future__ import annotations

from dataclasses import dataclass

from .messages import (
    AddOrder,
    ITCHMessage,
    OrderCancel,
    OrderDelete,
    OrderExecuted,
    OrderExecutedWithPrice,
    OrderReplace,
)


class OrderBookError(RuntimeError):
    """Raised when an event would make the reconstructed book inconsistent."""


@dataclass(slots=True)
class _Order:
    reference: int
    side: str
    shares: int
    price: int


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    symbol: str
    timestamp: int
    best_bid: int | None
    best_ask: int | None
    best_bid_size: int
    best_ask_size: int

    @property
    def spread(self) -> int | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    @property
    def mid_price_x2(self) -> int | None:
        """Twice the mid-price in ``price_4`` units, represented exactly."""

        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_bid + self.best_ask


class LimitOrderBook:
    """Reconstruct the displayed book for one stock symbol.

    Strict mode treats references to unknown orders and quantity underflows as
    errors. This is useful for detecting an incomplete replay or parser bug.
    """

    def __init__(self, symbol: str, *, strict: bool = True) -> None:
        symbol = symbol.strip().upper()
        if not symbol:
            raise ValueError("symbol must not be empty")
        self.symbol = symbol
        self.strict = strict
        self.orders: dict[int, _Order] = {}
        # Execute/cancel/delete messages contain only an order reference, not a
        # stock symbol. Remember non-target orders so a complete multi-symbol
        # feed can be replayed without reporting false "unknown order" errors.
        self._other_orders: dict[int, int] = {}
        self.bids: dict[int, int] = {}
        self.asks: dict[int, int] = {}
        self.timestamp = 0

    def _levels(self, side: str) -> dict[int, int]:
        if side == "B":
            return self.bids
        if side == "S":
            return self.asks
        raise OrderBookError(f"invalid order side {side!r}")

    def _change_level(self, side: str, price: int, delta: int) -> None:
        levels = self._levels(side)
        new_size = levels.get(price, 0) + delta
        if new_size < 0:
            raise OrderBookError(
                f"negative aggregate size at side={side}, price={price}"
            )
        if new_size == 0:
            levels.pop(price, None)
        else:
            levels[price] = new_size

    def _unknown_order(self, reference: int) -> None:
        if self.strict:
            raise OrderBookError(f"unknown order reference {reference}")

    def _reduce_other(self, reference: int, shares: int) -> bool:
        remaining = self._other_orders.get(reference)
        if remaining is None:
            return False
        if shares <= 0:
            raise OrderBookError(f"reduction must be positive, got {shares}")
        if shares > remaining:
            raise OrderBookError(
                f"order {reference} has {remaining} shares; cannot reduce by {shares}"
            )
        remaining -= shares
        if remaining == 0:
            del self._other_orders[reference]
        else:
            self._other_orders[reference] = remaining
        return True

    def _reduce(self, reference: int, shares: int) -> None:
        order = self.orders.get(reference)
        if order is None:
            self._unknown_order(reference)
            return
        if shares <= 0:
            raise OrderBookError(f"reduction must be positive, got {shares}")
        if shares > order.shares:
            raise OrderBookError(
                f"order {reference} has {order.shares} shares; cannot reduce by {shares}"
            )

        self._change_level(order.side, order.price, -shares)
        order.shares -= shares
        if order.shares == 0:
            del self.orders[reference]

    def _delete(self, reference: int) -> None:
        order = self.orders.get(reference)
        if order is None:
            self._unknown_order(reference)
            return
        self._change_level(order.side, order.price, -order.shares)
        del self.orders[reference]

    def apply(self, message: ITCHMessage) -> bool:
        """Apply one event and return whether it changed this symbol's book."""

        header = getattr(message, "header", None)
        if header is not None:
            self.timestamp = header.timestamp

        if isinstance(message, AddOrder):
            if (
                message.order_reference in self.orders
                or message.order_reference in self._other_orders
            ):
                raise OrderBookError(
                    f"duplicate order reference {message.order_reference}"
                )
            if message.shares <= 0:
                raise OrderBookError("added share quantity must be positive")
            if message.stock != self.symbol:
                self._other_orders[message.order_reference] = message.shares
                return False
            order = _Order(
                reference=message.order_reference,
                side=message.side,
                shares=message.shares,
                price=message.price,
            )
            self._change_level(order.side, order.price, order.shares)
            self.orders[order.reference] = order
            return True

        if isinstance(message, (OrderExecuted, OrderExecutedWithPrice)):
            if self._reduce_other(message.order_reference, message.executed_shares):
                return False
            if message.order_reference not in self.orders and not self.strict:
                return False
            self._reduce(message.order_reference, message.executed_shares)
            return True

        if isinstance(message, OrderCancel):
            if self._reduce_other(message.order_reference, message.cancelled_shares):
                return False
            if message.order_reference not in self.orders and not self.strict:
                return False
            self._reduce(message.order_reference, message.cancelled_shares)
            return True

        if isinstance(message, OrderDelete):
            if message.order_reference in self._other_orders:
                del self._other_orders[message.order_reference]
                return False
            if message.order_reference not in self.orders and not self.strict:
                return False
            self._delete(message.order_reference)
            return True

        if isinstance(message, OrderReplace):
            if message.shares <= 0:
                raise OrderBookError("replacement share quantity must be positive")
            other_shares = self._other_orders.pop(
                message.original_order_reference, None
            )
            if other_shares is not None:
                if (
                    message.new_order_reference in self.orders
                    or message.new_order_reference in self._other_orders
                ):
                    raise OrderBookError(
                        f"duplicate replacement reference {message.new_order_reference}"
                    )
                self._other_orders[message.new_order_reference] = message.shares
                return False
            original = self.orders.get(message.original_order_reference)
            if original is None:
                self._unknown_order(message.original_order_reference)
                return False
            if (
                message.new_order_reference in self.orders
                or message.new_order_reference in self._other_orders
            ):
                raise OrderBookError(
                    f"duplicate replacement reference {message.new_order_reference}"
                )
            side = original.side
            self._delete(message.original_order_reference)
            replacement = _Order(
                reference=message.new_order_reference,
                side=side,
                shares=message.shares,
                price=message.price,
            )
            self._change_level(side, replacement.price, replacement.shares)
            self.orders[replacement.reference] = replacement
            return True

        return False

    def snapshot(self) -> BookSnapshot:
        best_bid = max(self.bids, default=None)
        best_ask = min(self.asks, default=None)
        return BookSnapshot(
            symbol=self.symbol,
            timestamp=self.timestamp,
            best_bid=best_bid,
            best_ask=best_ask,
            best_bid_size=self.bids.get(best_bid, 0),
            best_ask_size=self.asks.get(best_ask, 0),
        )

