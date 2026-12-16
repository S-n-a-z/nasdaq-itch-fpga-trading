"""Command-line replay of a historical ITCH file into best-bid/offer CSV."""

from __future__ import annotations

import argparse
import csv
import gzip
import sys
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from typing import BinaryIO, Iterator, TextIO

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


def replay_to_csv(
    path: Path, output: TextIO, *, symbol: str, strict: bool = True,
    limit: int | None = None, end_ns: int | None = None,
) -> None:
    """Replay from the session start and write every change at the top of book."""
    book = LimitOrderBook(symbol, strict=strict)
    writer = csv.writer(output, lineterminator="\n")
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
    with _open_input(path) as stream:
        messages = iter_length_prefixed(stream)
        for message in islice(messages, max(0, limit) if limit is not None else None):
            header = getattr(message, "header", None)
            if end_ns is not None and header is not None and header.timestamp >= end_ns:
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


def main() -> int:
    args = _args()
    replay_to_csv(
        args.path, sys.stdout, symbol=args.symbol, strict=not args.lenient, limit=args.limit
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

