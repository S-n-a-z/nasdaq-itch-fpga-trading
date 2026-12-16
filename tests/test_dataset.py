from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from itch_pipeline.dataset import Example, build_examples, chronological_split
from itch_pipeline.order_book import BookSnapshot


def quote(ts: int, bid: int, ask: int | None = None) -> BookSnapshot:
    return BookSnapshot("QQQ", ts, bid, bid + 100 if ask is None else ask, 200, 100)


class DatasetTests(unittest.TestCase):
    def test_features_use_present_and_past_but_label_uses_horizon(self) -> None:
        history = [quote(1, 1000), quote(2, 1100), quote(3, 4000)]
        up = build_examples(history + [quote(4, 1151)], horizon=2, threshold_price_4=50)[0]
        flat = build_examples(history + [quote(4, 1050)], horizon=2, threshold_price_4=50)[0]
        down = build_examples(history + [quote(4, 1049)], horizon=2, threshold_price_4=50)[0]

        self.assertEqual((up.timestamp_ns, up.target_ns), (2, 4))
        self.assertEqual(up.features, (100.0, 200.0, 100.0, 1 / 3, 200.0))
        self.assertEqual(up.features, flat.features)
        self.assertEqual(up.features, down.features)
        self.assertEqual([up.label, flat.label, down.label], ["up", "flat", "down"])

    def test_locked_quote_breaks_the_lookback_and_horizon(self) -> None:
        history = [quote(1, 1000), quote(2, 1100), quote(3, 900, 900),
                   quote(4, 1000), quote(5, 1100), quote(6, 1200)]
        examples = build_examples(history, horizon=1, threshold_price_4=0)
        self.assertEqual([(row.timestamp_ns, row.target_ns) for row in examples], [(5, 6)])

    def test_split_purges_future_labels_and_keeps_equal_times_together(self) -> None:
        examples = [Example(i // 2, i // 2 + 2, (0.0,), "up") for i in range(100)]
        train, validation, test = chronological_split(examples)

        self.assertLess(max(row.target_ns for row in train), validation[0].timestamp_ns)
        self.assertLess(max(row.target_ns for row in validation), test[0].timestamp_ns)
        self.assertEqual([len(train), len(validation), len(test)], [66, 10, 16])


if __name__ == "__main__":
    unittest.main()
