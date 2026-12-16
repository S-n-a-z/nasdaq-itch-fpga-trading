from __future__ import annotations

import io
import struct
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from itch_pipeline.messages import (  # noqa: E402
    AddOrder,
    OrderExecutedWithPrice,
    Trade,
    UnknownMessage,
)
from itch_pipeline.parser import (  # noqa: E402
    ITCHParseError,
    iter_length_prefixed,
    parse_message,
)
from itch_pipeline.replay import replay_to_csv  # noqa: E402
from itch_pipeline.sample import _ArchivePrefix, _download_block  # noqa: E402


def header(message_type: str, *, timestamp: int = 123_456_789) -> bytes:
    return (
        message_type.encode("ascii")
        + struct.pack(">HH", 17, 23)
        + timestamp.to_bytes(6, "big")
    )


def add_payload(
    *,
    reference: int = 99,
    side: str = "B",
    shares: int = 250,
    stock: str = "AAPL",
    price: int = 1_875_000,
    timestamp: int = 123_456_789,
) -> bytes:
    return (
        header("A", timestamp=timestamp)
        + reference.to_bytes(8, "big")
        + side.encode("ascii")
        + shares.to_bytes(4, "big")
        + stock.ljust(8).encode("ascii")
        + price.to_bytes(4, "big")
    )


class ParserTests(unittest.TestCase):
    def test_add_order(self) -> None:
        message = parse_message(add_payload())
        self.assertIsInstance(message, AddOrder)
        assert isinstance(message, AddOrder)
        self.assertEqual(message.header.timestamp, 123_456_789)
        self.assertEqual(message.order_reference, 99)
        self.assertEqual(message.side, "B")
        self.assertEqual(message.shares, 250)
        self.assertEqual(message.stock, "AAPL")
        self.assertEqual(message.price, 1_875_000)

    def test_executed_with_price(self) -> None:
        payload = (
            header("C")
            + (77).to_bytes(8, "big")
            + (10).to_bytes(4, "big")
            + (456).to_bytes(8, "big")
            + b"Y"
            + (1_876_000).to_bytes(4, "big")
        )
        message = parse_message(payload)
        self.assertIsInstance(message, OrderExecutedWithPrice)
        assert isinstance(message, OrderExecutedWithPrice)
        self.assertTrue(message.printable)
        self.assertEqual(message.execution_price, 1_876_000)

    def test_trade(self) -> None:
        payload = (
            header("P")
            + (0).to_bytes(8, "big")
            + b"S"
            + (40).to_bytes(4, "big")
            + b"MSFT    "
            + (4_201_200).to_bytes(4, "big")
            + (987).to_bytes(8, "big")
        )
        message = parse_message(payload)
        self.assertIsInstance(message, Trade)
        assert isinstance(message, Trade)
        self.assertEqual(message.stock, "MSFT")
        self.assertEqual(message.match_number, 987)

    def test_unknown_message_is_preserved(self) -> None:
        payload = header("S") + b"O"
        message = parse_message(payload)
        self.assertEqual(message, UnknownMessage(message_type="S", raw=payload))

    def test_length_prefixed_stream(self) -> None:
        payload = add_payload()
        stream = io.BytesIO(len(payload).to_bytes(2, "big") + payload)
        messages = list(iter_length_prefixed(stream))
        self.assertEqual(len(messages), 1)
        self.assertIsInstance(messages[0], AddOrder)

    def test_truncated_frame_raises(self) -> None:
        stream = io.BytesIO(b"\x00\x24too short")
        with self.assertRaisesRegex(ITCHParseError, "truncated ITCH payload"):
            list(iter_length_prefixed(stream))

    def test_wrong_known_message_length_raises(self) -> None:
        with self.assertRaisesRegex(ITCHParseError, "expected 36"):
            parse_message(add_payload()[:-1])

    def test_batch_replay_stops_at_exclusive_end(self) -> None:
        bid = add_payload(timestamp=100)
        ask = add_payload(reference=100, side="S", price=1_875_100, timestamp=200)
        frames = b"".join(len(item).to_bytes(2, "big") + item for item in (bid, ask))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.itch"
            path.write_bytes(frames)
            output = io.StringIO()
            replay_to_csv(path, output, symbol="AAPL", end_ns=200)

        header_row, quote = output.getvalue().splitlines()
        self.assertIn("best_ask_price_4", header_row)
        self.assertEqual(quote.split(",")[:5], ["100", "AAPL", "1875000", "250", ""])

    def test_archive_stream_preserves_bytes_across_range_boundaries(self) -> None:
        archive = b"abcdefghijkl"
        with (
            patch("itch_pipeline.sample.BLOCK_BYTES", 4),
            patch("itch_pipeline.sample._download_block",
                  side_effect=lambda _url, start: (archive[start:start + 4], len(archive))),
            ThreadPoolExecutor() as workers,
        ):
            stream = _ArchivePrefix("sample", workers)
            self.assertEqual(stream.read(2), b"ab")
            self.assertEqual(stream.read(7), b"cdefghi")
            self.assertEqual(stream.read(10), b"jkl")
            self.assertEqual(stream.read(1), b"")

    def test_archive_retries_the_failed_byte_range(self) -> None:
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = 206
        response.headers = {"Content-Range": "bytes 4-7/12"}
        response.read.return_value = b"efgh"
        with (
            patch("itch_pipeline.sample.BLOCK_BYTES", 4),
            patch("itch_pipeline.sample.urlopen",
                  side_effect=[ConnectionResetError(), response]) as request,
        ):
            self.assertEqual(_download_block("https://example.test/sample.gz", 4), (b"efgh", 12))
        ranges = [call.args[0].get_header("Range") for call in request.call_args_list]
        self.assertEqual(ranges, ["bytes=4-7", "bytes=4-7"])


if __name__ == "__main__":
    unittest.main()

