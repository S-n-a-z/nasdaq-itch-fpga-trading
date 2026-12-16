"""Causal feature vectors and future midpoint labels from replay CSVs."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .order_book import BookSnapshot

FEATURE_NAMES = (
    "spread_price_4",
    "bid_size",
    "ask_size",
    "size_imbalance",
    "mid_change_x2",
)
CLASSES = ("down", "flat", "up")
_FIELDS = {
    "timestamp_ns", "symbol", "best_bid_price_4", "best_bid_size",
    "best_ask_price_4", "best_ask_size",
}


@dataclass(frozen=True, slots=True)
class Example:
    timestamp_ns: int
    target_ns: int
    features: tuple[float, ...]
    label: str


def read_snapshots(path: Path) -> list[BookSnapshot]:
    """Read a single-symbol, single-session output from the replay CLI."""
    snapshots: list[BookSnapshot] = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if missing := _FIELDS.difference(reader.fieldnames or ()):
            raise ValueError(f"missing replay CSV fields: {', '.join(sorted(missing))}")
        for row in reader:
            try:
                snapshot = BookSnapshot(
                    symbol=row["symbol"].strip(),
                    timestamp=int(row["timestamp_ns"]),
                    best_bid=int(row["best_bid_price_4"]) if row["best_bid_price_4"] else None,
                    best_ask=int(row["best_ask_price_4"]) if row["best_ask_price_4"] else None,
                    best_bid_size=int(row["best_bid_size"]),
                    best_ask_size=int(row["best_ask_size"]),
                )
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid quote on CSV line {reader.line_num}") from exc
            if not snapshot.symbol or not 0 <= snapshot.timestamp < 86_400 * 10**9:
                raise ValueError(f"invalid symbol or session timestamp on CSV line {reader.line_num}")
            if snapshots and snapshot.symbol != snapshots[0].symbol:
                raise ValueError("train on one symbol at a time")
            if snapshots and snapshot.timestamp < snapshots[-1].timestamp:
                raise ValueError("quote timestamps decreased; use one session in replay order")
            snapshots.append(snapshot)
    if not snapshots:
        raise ValueError("replay CSV contains no snapshots")
    return snapshots


def _valid_quote(quote: BookSnapshot) -> bool:
    return (
        quote.best_bid is not None
        and quote.best_ask is not None
        and 0 < quote.best_bid < quote.best_ask
        and quote.best_bid_size > 0
        and quote.best_ask_size > 0
    )


def build_examples(
    snapshots: Sequence[BookSnapshot], *, horizon: int, threshold_price_4: int
) -> list[Example]:
    """Predict the midpoint move after `horizon` consecutive BBO updates.

    An invalid quote breaks the sequence. Features at t use only t and t-1.
    The threshold is in ITCH price units and applies inclusively to the flat class.
    """
    if horizon < 1 or threshold_price_4 < 0:
        raise ValueError("horizon must be positive and threshold must be nonnegative")
    examples: list[Example] = []
    segment_start = 0
    threshold_x2 = 2 * threshold_price_4
    for target_idx, target in enumerate(snapshots):
        if not _valid_quote(target):
            segment_start = target_idx + 1
            continue
        idx = target_idx - horizon
        if idx <= segment_start:
            continue
        now, previous = snapshots[idx], snapshots[idx - 1]
        midpoint, prior_midpoint, future_midpoint = (
            now.mid_price_x2, previous.mid_price_x2, target.mid_price_x2
        )
        spread = now.spread
        assert None not in (midpoint, prior_midpoint, future_midpoint, spread)
        bid_size, ask_size = now.best_bid_size, now.best_ask_size
        change = future_midpoint - midpoint
        if change > threshold_x2:
            label = "up"
        elif change < -threshold_x2:
            label = "down"
        else:
            label = "flat"
        examples.append(
            Example(now.timestamp, target.timestamp, (
                float(spread),
                float(bid_size),
                float(ask_size),
                (bid_size - ask_size) / (bid_size + ask_size),
                float(midpoint - prior_midpoint),
            ), label)
        )
    return examples


def chronological_split(
    examples: Sequence[Example],
) -> tuple[list[Example], list[Example], list[Example]]:
    """Split approximately 70/15/15, purging labels that touch the next split."""
    n = len(examples)
    if n < 20:
        raise ValueError("at least 20 labelled rows are needed; replay a longer interval")
    validation_start = examples[70 * n // 100].timestamp_ns
    test_start = examples[85 * n // 100].timestamp_ns
    train: list[Example] = []
    validation: list[Example] = []
    test: list[Example] = []
    for example in examples:
        if example.target_ns < validation_start:
            train.append(example)
        elif validation_start <= example.timestamp_ns and example.target_ns < test_start:
            validation.append(example)
        elif example.timestamp_ns >= test_start:
            test.append(example)
    if not all((train, validation, test)):
        raise ValueError("empty chronological split after purging boundary labels")
    return train, validation, test
