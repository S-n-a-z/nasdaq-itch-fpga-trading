"""Replay ITCH, train the three baselines, and save figures for one session."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

# Edit these values, then click Run Python File in VS Code.
SOURCE = "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/01302020.NASDAQ_ITCH50.gz"
SESSION = "2020-01-30"
SYMBOL = "QQQ"
START, END = "09:30:00", "09:32:45"
HORIZON = 10
FLAT_THRESHOLD = 50  # One unit is $0.0001.
REFERENCE_RESULTS = "results/qqq_2019-12-30/metrics.json"
REFERENCE_SESSION = "2019-12-30"
OUTPUT_DIR = None  # Defaults to results/<symbol>_<session>.

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from itch_pipeline.batch_figures import MODEL_NAMES, write_figures
from itch_pipeline.order_book import OrderBookError
from itch_pipeline.replay import replay_to_csv
from itch_pipeline.sample import capture_symbol
from itch_pipeline.train import session_time_ns, train


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=SOURCE, help="ITCH file, replay CSV or sample HTTPS URL")
    parser.add_argument("--session", default=SESSION, help="trading date (YYYY-MM-DD)")
    parser.add_argument("--symbol", default=SYMBOL)
    parser.add_argument("--start", default=START, help="inclusive start in US Eastern feed time")
    parser.add_argument("--end", default=END, help="exclusive end in US Eastern feed time")
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--threshold-price-4", type=int, default=FLAT_THRESHOLD)
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--reference", default=REFERENCE_RESULTS, help="earlier metrics JSON")
    reference.add_argument("--no-reference", action="store_true")
    parser.add_argument("--reference-session", default=REFERENCE_SESSION)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    try:
        args.session = date.fromisoformat(args.session).isoformat()
        args.start_ns, args.end_ns = session_time_ns(args.start), session_time_ns(args.end)
    except (ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
    args.symbol = args.symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,7}", args.symbol):
        parser.error("use a symbol of one to eight characters, such as QQQ")
    if args.start_ns >= args.end_ns:
        parser.error("--start must be before --end")
    if args.horizon < 1 or args.threshold_price_4 < 0:
        parser.error("horizon must be positive and threshold must be nonnegative")
    return args


def _source_path(args: argparse.Namespace) -> Path:
    if urlsplit(args.source).scheme != "https":
        return ROOT / args.source
    source_key = hashlib.sha256(args.source.encode()).hexdigest()[:10]
    cache = ROOT / "data" / f"{args.symbol}_{args.session}_{args.end_ns}_{source_key}.itch"
    if not cache.is_file():
        capture_symbol(args.source, cache, symbol=args.symbol, end_ns=args.end_ns)
    return cache


def _check_comparison(reference: dict, current: dict) -> None:
    settings = ("horizon_bbo_updates", "threshold_price_4", "start_ns", "end_ns", "seed")
    mismatch = [
        key for key in settings if reference["settings"][key] != current["settings"][key]
    ]
    if reference["input"]["symbol"] != current["input"]["symbol"]:
        mismatch.append("symbol")
    for key in ("feature_order", "class_order"):
        if tuple(reference[key]) != tuple(current[key]):
            mismatch.append(key)
    if set(reference["models"]) != set(current["models"]):
        mismatch.append("models")
    if mismatch:
        fields = ", ".join(mismatch)
        raise ValueError(f"reference differs in {fields}; pick a matching run or use --no-reference")
    if reference["settings"]["scikit_learn"] != current["settings"]["scikit_learn"]:
        print("Comparison uses different scikit-learn versions. See each run's metrics JSON.")


def _write_comparison(path: Path, sessions: list[tuple[str, dict]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "session", "model", "test_rows", "accuracy", "macro_f1",
            "recall_down", "recall_flat", "recall_up",
        ])
        for session, result in sessions:
            print(f"\n{session} | {result['splits']['test']['rows']:,} held-out examples")
            for name, label in MODEL_NAMES.items():
                model = result["models"][name]
                stats = model["test"]
                matrix = dict(zip(result["class_order"], stats["confusion_matrix"]))
                recall = [
                    matrix[cls][result["class_order"].index(cls)] / sum(matrix[cls])
                    if sum(matrix[cls]) else None
                    for cls in ("down", "flat", "up")
                ]
                writer.writerow([
                    session, name, result["splits"]["test"]["rows"],
                    stats["accuracy"], stats["macro_f1"], *recall,
                ])
                print(f"  {label:14} accuracy {stats['accuracy']:.2%}   macro-F1 {stats['macro_f1']:.4f}")
                for message in model.get("fit_warnings", ()):
                    print(f"    Fit warning: {message}")


def run(args: argparse.Namespace) -> Path:
    sessions = []
    if args.reference and not args.no_reference:
        reference = json.loads((ROOT / args.reference).read_text(encoding="utf-8"))
        sessions.append((reference["input"].get("session", args.reference_session), reference))
    source_path = _source_path(args)
    default_output = Path("results") / f"{args.symbol.lower()}_{args.session}"
    result_path = ROOT / (args.output_dir or default_output)
    result_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=result_path.parent) as tmp:
        output = Path(tmp)
        quotes = output / "quotes.csv"
        if source_path.suffix.lower() == ".csv":
            shutil.copyfile(source_path, quotes)
        else:
            print(f"Replaying {source_path.name} in strict mode", flush=True)
            with quotes.open("w", encoding="utf-8", newline="") as stream:
                replay_to_csv(source_path, stream, symbol=args.symbol, end_ns=args.end_ns)

        print(f"Training {args.symbol} on {args.session}, {args.start} to {args.end} ET", flush=True)
        result = train(argparse.Namespace(
            csv=quotes, start=args.start_ns, end=args.end_ns, horizon=args.horizon,
            threshold_price_4=args.threshold_price_4,
        ))
        if result["input"]["symbol"] != args.symbol:
            raise ValueError("the replay CSV symbol does not match the requested symbol")
        result["input"].update({"source": args.source, "session": args.session})
        if sessions:
            _check_comparison(sessions[0][1], result)
        sessions.append((args.session, result))

        (output / "metrics.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        write_figures(output, quotes, sessions, window=f"{args.start}–{args.end}")
        _write_comparison(output / "comparison.csv", sessions)
        result_path.mkdir(exist_ok=True)
        for artifact in output.iterdir():
            artifact.replace(result_path / artifact.name)
    return result_path


def main() -> int:
    args = _arguments()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        result_path = run(args)
    except ModuleNotFoundError as exc:
        print(f'Missing dependency ({exc}). In the Python folder, run: python -m pip install -e ".[ml]"',
              file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, OrderBookError) as exc:
        print(f"Batch failed: {exc}", file=sys.stderr)
        return 2
    print(f"\nResults and figures: {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
