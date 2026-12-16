"""Compare class weighting and a confidence gate across two QQQ openings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN_DATE = "2026-12-13"
sys.path.insert(0, str(ROOT / "src"))

from itch_pipeline.dataset import (
    CLASSES, FEATURE_NAMES, build_examples, chronological_split, read_snapshots,
)
from itch_pipeline.train import SEED, make_baseline_models, session_time_ns

START_NS = session_time_ns("09:30")
END_NS = session_time_ns("09:32:45")
HORIZON = 10
THRESHOLD = 50
GATE_MARGINS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60)
MIN_COVERAGE = 0.05
TRAIN_DATE, TEST_DATE = "2019-12-30", "2020-01-30"
MODEL_NAMES = {
    "majority": "Majority",
    "logistic": "Logistic",
    "logistic_weighted": "Logistic, weighted",
    "mlp_8_relu": "MLP",
    "mlp_weighted": "MLP, weighted",
}


def load_window(path: Path) -> list:
    snapshots = read_snapshots(path)
    if snapshots[0].symbol != "QQQ":
        raise ValueError(f"{path.name} does not contain QQQ")
    return build_examples(
        [row for row in snapshots if START_NS <= row.timestamp < END_NS],
        horizon=HORIZON, threshold_price_4=THRESHOLD,
    )


def describe(rows: list) -> dict:
    return {
        "samples": len(rows), "classes": dict(Counter(row.label for row in rows)),
        "first_feature_ns": rows[0].timestamp_ns, "last_target_ns": rows[-1].target_ns,
    }


def measure(y, predicted) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, labels=CLASSES, average="macro", zero_division=0)),
        "recall": dict(zip(CLASSES, recall_score(y, predicted, labels=CLASSES, average=None,
                                                zero_division=0).tolist())),
        "confusion_matrix": confusion_matrix(y, predicted, labels=CLASSES).tolist(),
    }


def gate_sweep(model, x, y) -> list[dict]:
    import numpy as np

    probabilities = model.predict_proba(x)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    scores = np.sort(probabilities, axis=1)
    margin = scores[:, -1] - scores[:, -2]
    sweep = []
    for threshold in GATE_MARGINS:
        accepted = (predicted != "flat") & (margin >= threshold)
        kept = int(accepted.sum())
        correct = int((accepted & (predicted == y)).sum())
        sweep.append({
            "threshold": threshold, "accepted": kept, "correct": correct,
            "coverage": kept / len(y), "hit_rate": correct / kept if kept else None,
        })
    return sweep


def run(december: Path, january: Path) -> dict:
    import numpy as np
    import sklearn
    from sklearn.base import clone
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight

    training, validation, december_unused = chronological_split(load_window(december))
    later = load_window(january)
    x_train = np.asarray([r.features for r in training])
    y_train = np.asarray([r.label for r in training])
    x_val, y_val = np.asarray([r.features for r in validation]), np.asarray([r.label for r in validation])
    x_test, y_test = np.asarray([r.features for r in later]), np.asarray([r.label for r in later])
    sample_weight = compute_sample_weight("balanced", y_train)
    weights = compute_class_weight("balanced", classes=np.asarray(CLASSES), y=y_train)
    models = make_baseline_models()
    models["logistic_weighted"] = clone(models["logistic"])
    models["mlp_weighted"] = clone(models["mlp_8_relu"])
    fit_params = {
        "logistic_weighted": {"logisticregression__sample_weight": sample_weight},
        "mlp_weighted": {"mlpclassifier__sample_weight": sample_weight},
    }
    metrics = {}
    for key in MODEL_NAMES:
        model = models[key]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_train, y_train, **fit_params.get(key, {}))
        metrics[key] = {
            "validation": measure(y_val, model.predict(x_val)),
            "later_session": measure(y_test, model.predict(x_test)),
            "fit_warnings": [str(warning.message) for warning in caught],
        }

    gated_model = models["mlp_weighted"]
    validation_sweep = gate_sweep(gated_model, x_val, y_val)
    candidates = [row for row in validation_sweep if row["coverage"] >= MIN_COVERAGE]
    selected = max(candidates, key=lambda row: (row["hit_rate"], row["coverage"]), default=None)
    later_sweep = gate_sweep(gated_model, x_test, y_test)
    return {
        "run_date": RUN_DATE, "symbol": "QQQ", "features": FEATURE_NAMES, "classes": CLASSES,
        "input": {
            label: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for label, path in ((TRAIN_DATE, december), (TEST_DATE, january))
        },
        "settings": {
            "window_et": ["09:30:00", "09:32:45"], "horizon_updates": HORIZON,
            "flat_threshold_price_4": THRESHOLD, "seed": SEED,
            "scikit_learn": sklearn.__version__, "numpy": np.__version__,
            "loss_weights": dict(zip(CLASSES, weights.tolist())),
        },
        "splits": {
            "december_training": describe(training), "december_validation": describe(validation),
            "december_unused": describe(december_unused), "january_evaluation": describe(later),
        },
        "models": metrics,
        "gate": {
            "model": "mlp_weighted", "score": "top_two_softmax_score_margin",
            "minimum_validation_coverage": MIN_COVERAGE,
            "selected_threshold": selected["threshold"] if selected else None,
            "validation": validation_sweep, "later_session": later_sweep,
        },
    }


def save_outputs(result: dict, folder: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    with (folder / "model_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("model", "split", "accuracy", "macro_f1", "recall_down", "recall_flat", "recall_up"))
        for key, model in result["models"].items():
            for split in ("validation", "later_session"):
                scores = model[split]
                writer.writerow((key, split, scores["accuracy"], scores["macro_f1"],
                                 *(scores["recall"][c] for c in CLASSES)))
    with (folder / "gate_sweep.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "split", "threshold", "accepted", "correct", "coverage", "hit_rate",
        ])
        writer.writeheader()
        for split in ("validation", "later_session"):
            writer.writerows({"split": split, **row} for row in result["gate"][split])

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), layout="constrained")
    positions = range(len(MODEL_NAMES))
    labels = list(MODEL_NAMES.values())
    model_scores = [result["models"][key]["later_session"] for key in MODEL_NAMES]
    colors = ["#58788c", "#58788c", "#ad5928", "#58788c", "#ad5928"]
    bars = axes[0].barh(positions, [m["macro_f1"] for m in model_scores], color=colors)
    axes[0].bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
    axes[0].set(xlim=(0, 1), xlabel="Macro-F1")
    for i, (label, color) in enumerate(zip(CLASSES, ("#2f6084", "#8397a5", "#b86130"))):
        axes[1].scatter([m["recall"][label] for m in model_scores],
                        [j + (i - 1) * 0.17 for j in positions], color=color, label=label.title())
    axes[1].set(xlim=(-0.04, 1.04), xlabel="Per-class recall")
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(loc="lower right", frameon=False)
    for ax in axes:
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("QQQ cross-session evaluation, December training and January evaluation")
    fig.savefig(folder / "cross_session_models.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.7, 4.1), layout="constrained")
    gate = result["gate"]
    for split, name, color in (("validation", "December validation", "#2f6084"),
                               ("later_session", "January evaluation", "#b86130")):
        rows = [r for r in gate[split] if r["hit_rate"] is not None]
        ax.plot([r["coverage"] for r in rows], [r["hit_rate"] for r in rows],
                "o-", ms=4, label=name, color=color)
        for row in rows:
            if row["threshold"] == gate["selected_threshold"]:
                ax.scatter(row["coverage"], row["hit_rate"], marker="*", color=color,
                           edgecolor="white", linewidth=0.6, s=190, zorder=4)
    ax.set(title="Confidence gate on the weighted neural model",
           xlabel="Accepted directional predictions (% of all examples)",
           ylabel="Correct direction (% of accepted predictions)")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.23)
    ax.legend(title="Star marks the validation-selected threshold", frameon=False)
    fig.savefig(folder / "confidence_gate.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--december", type=Path, default=ROOT / f"results/qqq_{TRAIN_DATE}/quotes.csv")
    parser.add_argument("--january", type=Path, default=ROOT / f"results/qqq_{TEST_DATE}/quotes.csv")
    parser.add_argument("--output", type=Path, default=ROOT / f"results/{RUN_DATE}/qqq-cross-session")
    args = parser.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    result = run(args.december, args.january)
    save_outputs(result, args.output)
    for key, model in result["models"].items():
        print(f"{key:18} January macro-F1 {model['later_session']['macro_f1']:.4f}")
    print(f"Validation-selected threshold: {result['gate']['selected_threshold']}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
