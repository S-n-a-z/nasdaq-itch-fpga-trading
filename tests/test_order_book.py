from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from itch_pipeline.messages import (  # noqa: E402
    AddOrder,
    MessageHeader,
    OrderCancel,
    OrderDelete,
    OrderExecuted,
    OrderReplace,
    Trade,
)
from itch_pipeline.order_book import LimitOrderBook, OrderBookError  # noqa: E402


def h(message_type: str, timestamp: int = 100) -> MessageHeader:
    return MessageHeader(message_type, 1, 2, timestamp)


def add(
    reference: int,
    side: str,
    shares: int,
    price: int,
    *,
    stock: str = "AAPL",
    timestamp: int = 100,
) -> AddOrder:
    return AddOrder(h("A", timestamp), reference, side, shares, stock, price)


class OrderBookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.book = LimitOrderBook("AAPL")

    def test_best_prices_and_level_aggregation(self) -> None:
        self.book.apply(add(1, "B", 100, 1_900_000))
        self.book.apply(add(2, "B", 50, 1_900_000))
        self.book.apply(add(3, "B", 200, 1_899_000))
        self.book.apply(add(4, "S", 80, 1_901_000))
        self.book.apply(add(5, "S", 40, 1_902_000))

        snapshot = self.book.snapshot()
        self.assertEqual(snapshot.best_bid, 1_900_000)
        self.assertEqual(snapshot.best_bid_size, 150)
        self.assertEqual(snapshot.best_ask, 1_901_000)
        self.assertEqual(snapshot.best_ask_size, 80)
        self.assertEqual(snapshot.spread, 1_000)
        self.assertEqual(snapshot.mid_price_x2, 3_801_000)

    def test_execute_cancel_delete_and_replace(self) -> None:
        self.book.apply(add(10, "B", 100, 1_900_000))
        self.book.apply(OrderExecuted(h("E", 101), 10, 25, 500))
        self.assertEqual(self.book.snapshot().best_bid_size, 75)

        self.book.apply(OrderCancel(h("X", 102), 10, 15))
        self.assertEqual(self.book.snapshot().best_bid_size, 60)

        self.book.apply(OrderReplace(h("U", 103), 10, 11, 40, 1_899_000))
        self.assertNotIn(10, self.book.orders)
        self.assertIn(11, self.book.orders)
        self.assertEqual(self.book.snapshot().best_bid, 1_899_000)
        self.assertEqual(self.book.snapshot().best_bid_size, 40)

        self.book.apply(OrderDelete(h("D", 104), 11))
        self.assertIsNone(self.book.snapshot().best_bid)

    def test_other_symbol_is_ignored(self) -> None:
        changed = self.book.apply(add(1, "B", 100, 5_000, stock="MSFT"))
        self.assertFalse(changed)
        self.assertEqual(self.book.orders, {})
        self.assertEqual(self.book.bids, {})

        # Later order events carry no stock field. The reference is still
        # recognised as belonging to MSFT and must not fail strict replay.
        changed = self.book.apply(OrderExecuted(h("E"), 1, 25, 123))
        self.assertFalse(changed)
        changed = self.book.apply(OrderDelete(h("D"), 1))
        self.assertFalse(changed)

    def test_trade_does_not_mutate_visible_book(self) -> None:
        self.book.apply(add(1, "B", 100, 1_900_000))
        before = self.book.snapshot()
        trade = Trade(h("P", 200), 0, "B", 50, "AAPL", 1_900_500, 800)
        self.assertFalse(self.book.apply(trade))
        self.assertEqual(self.book.snapshot().best_bid, before.best_bid)
        self.assertEqual(self.book.snapshot().best_bid_size, before.best_bid_size)

    def test_quantity_underflow_is_detected(self) -> None:
        self.book.apply(add(1, "S", 10, 1_901_000))
        with self.assertRaisesRegex(OrderBookError, "cannot reduce"):
            self.book.apply(OrderCancel(h("X"), 1, 11))

    def test_zero_quantity_replacement_is_rejected(self) -> None:
        self.book.apply(add(1, "B", 10, 1_900_000))
        with self.assertRaisesRegex(OrderBookError, "must be positive"):
            self.book.apply(OrderReplace(h("U"), 1, 2, 0, 1_899_000))

    def test_lenient_mode_ignores_untracked_references(self) -> None:
        book = LimitOrderBook("AAPL", strict=False)
        changed = book.apply(OrderDelete(h("D"), 999))
        self.assertFalse(changed)


if __name__ == "__main__":
    unittest.main()

