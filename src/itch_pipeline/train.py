"""Train and evaluate first-pass midpoint-movement models on replay CSVs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from collections import Counter
from datetime import time
from pathlib import Path
from statistics import median

from .dataset import (
    CLASSES,
    FEATURE_NAMES,
    build_examples,
    chronological_split,
    read_snapshots,
)

SEED = 42


def session_time_ns(value: str) -> int:
    try:
        clock = time.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("time must be HH:MM[:SS]") from exc
    if clock.tzinfo is not None:
        raise argparse.ArgumentTypeError("use a market-session time without a timezone")
    seconds = 3600 * clock.hour + 60 * clock.minute + clock.second
    return seconds * 10**9 + clock.microsecond * 1000


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="single-session output from itch_pipeline.replay")
    parser.add_argument("--start", type=session_time_ns, default=0, help="inclusive feed-clock time")
    parser.add_argument(
        "--end", type=session_time_ns, default=86_400 * 10**9, help="exclusive feed-clock time"
    )
    parser.add_argument("--horizon", type=int, default=10, help="number of BBO updates ahead")
    parser.add_argument(
        "--threshold-price-4", type=int, default=50, help="flat-band half-width in $0.0001 units"
    )
    parser.add_argument(
        "--output", type=Path, help="write metrics and floating-point MLP parameters to JSON"
    )
    args = parser.parse_args()
    if args.start >= args.end:
        parser.error("--start must be before --end")
    return args


def make_baseline_models() -> dict:
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "mlp_8_relu": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(8,), solver="lbfgs", max_iter=600, random_state=SEED
            ),
        ),
    }


def train(args: argparse.Namespace) -> dict:
    import sklearn
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    snapshots = read_snapshots(args.csv)
    window = [quote for quote in snapshots if args.start <= quote.timestamp < args.end]
    examples = build_examples(
        window, horizon=args.horizon, threshold_price_4=args.threshold_price_4
    )
    train_rows, validation, test = chronological_split(examples)
    x_train = [row.features for row in train_rows]
    y_train = [row.label for row in train_rows]
    if missing := set(CLASSES).difference(y_train):
        names = ", ".join(sorted(missing))
        raise ValueError(f"training split lacks classes {names}; use a longer interval")

    models = make_baseline_models()
    splits = {"train": train_rows, "validation": validation, "test": test}
    scores = {}
    for name, model in models.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_train, y_train)
        scores[name] = {
            "fit_warnings": [str(warning.message) for warning in caught],
        }
        for split_name in ("validation", "test"):
            rows = splits[split_name]
            true = [row.label for row in rows]
            predicted = model.predict([row.features for row in rows])
            scores[name][split_name] = {
                "accuracy": accuracy_score(true, predicted),
                "macro_f1": f1_score(true, predicted, labels=CLASSES, average="macro", zero_division=0),
                "confusion_matrix": confusion_matrix(true, predicted, labels=CLASSES).tolist(),
            }
    scaler = models["mlp_8_relu"].named_steps["standardscaler"]
    network = models["mlp_8_relu"].named_steps["mlpclassifier"]
    with args.csv.open("rb") as stream:
        data_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "input": {"csv": args.csv.name, "sha256": data_hash, "symbol": snapshots[0].symbol},
        "settings": {
            "scikit_learn": sklearn.__version__, "seed": SEED,
            "horizon_bbo_updates": args.horizon, "threshold_price_4": args.threshold_price_4,
            "start_ns": args.start, "end_ns": args.end,
        },
        "window_snapshots": len(window),
        "labelled_rows": len(examples),
        "purged_rows": len(examples) - sum(map(len, splits.values())),
        "median_horizon_ns": median(row.target_ns - row.timestamp_ns for row in examples),
        "class_order": CLASSES,
        "feature_order": FEATURE_NAMES,
        "splits": {
            name: {
                "rows": len(rows), "label_counts": dict(Counter(row.label for row in rows)),
                "first_timestamp_ns": rows[0].timestamp_ns,
                "last_timestamp_ns": rows[-1].timestamp_ns,
                "last_target_ns": rows[-1].target_ns,
            }
            for name, rows in splits.items()
        },
        "models": scores,
        "mlp_parameters": {
            "classes": network.classes_.tolist(),
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "weights_input_by_output": [matrix.tolist() for matrix in network.coefs_],
            "biases": [bias.tolist() for bias in network.intercepts_],
        },
    }


def main() -> int:
    args = _arguments()
    try:
        results = train(args)
        if args.output:
            result_json = json.dumps(results, indent=2, allow_nan=False)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(result_json + "\n", encoding="utf-8")
    except ModuleNotFoundError as exc:
        print(
            f'Training dependency unavailable ({exc}). Install with: python -m pip install -e ".[ml]"',
            file=sys.stderr,
        )
        return 2
    except (OSError, ValueError) as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 2
    print(f"{results['input']['symbol']}: {results['labelled_rows']:,} labelled snapshots")
    for name, scores in results["models"].items():
        test = scores["test"]
        print(f"{name:12} test accuracy={test['accuracy']:.3f}, macro-F1={test['macro_f1']:.3f}")
        for message in scores["fit_warnings"]:
            print(f"  fit warning: {message}")
    if args.output:
        print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
