"""Command-line replay of a historical ITCH file into best-bid/offer CSV."""

from __future__ import annotations

import argparse
import csv
import gzip
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator

from .order_book import LimitOrderBook
from .parser import iter_length_prefixed


@contextmanager
def _open_input(path: Path) -> Iterator[BinaryIO]:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rb") as stream:
            yield stream
    else:
        with path.open("rb") as stream:
            yield stream


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay a length-prefixed Nasdaq ITCH 5.0 file."
    )
    parser.add_argument("path", type=Path, help="raw or .gz ITCH file")
    parser.add_argument("--symbol", required=True, help="stock symbol, e.g. AAPL")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="stop after this many feed messages (useful for smoke tests)",
    )
    parser.add_argument(
        "--lenient",
        action="store_true",
        help="ignore references to orders not present in the selected-symbol book",
    )
    return parser.parse_args()


def main() -> int:
    args = _args()
    book = LimitOrderBook(args.symbol, strict=not args.lenient)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "timestamp_ns",
            "symbol",
            "best_bid_price_4",
            "best_bid_size",
            "best_ask_price_4",
            "best_ask_size",
            "spread_price_4",
            "mid_price_x2",
        ]
    )

    previous = book.snapshot()
    with _open_input(args.path) as stream:
        for index, message in enumerate(iter_length_prefixed(stream), start=1):
            if args.limit is not None and index > args.limit:
                break
            if not book.apply(message):
                continue
            current = book.snapshot()
            if (
                current.best_bid,
                current.best_ask,
                current.best_bid_size,
                current.best_ask_size,
            ) == (
                previous.best_bid,
                previous.best_ask,
                previous.best_bid_size,
                previous.best_ask_size,
            ):
                continue
            writer.writerow(
                [
                    current.timestamp,
                    current.symbol,
                    "" if current.best_bid is None else current.best_bid,
                    current.best_bid_size,
                    "" if current.best_ask is None else current.best_ask,
                    current.best_ask_size,
                    "" if current.spread is None else current.spread,
                    "" if current.mid_price_x2 is None else current.mid_price_x2,
                ]
            )
            previous = current
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

