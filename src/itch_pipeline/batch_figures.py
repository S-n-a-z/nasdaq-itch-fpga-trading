"""Static figures for a single training batch and its reference results."""

from __future__ import annotations

from pathlib import Path

from .dataset import read_snapshots

MODEL_NAMES = {"majority": "Majority", "logistic": "Logistic", "mlp_8_relu": "8-neuron MLP"}
COLOURS = ("#30638E", "#A75421")


def write_figures(
    output: Path, quotes: Path, sessions: list[tuple[str, dict]], *, window: str
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    session, result = sessions[-1]
    symbol = result["input"]["symbol"]
    start_ns, end_ns = (result["settings"][key] for key in ("start_ns", "end_ns"))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), layout="constrained")
    x = range(len(MODEL_NAMES))
    width = 0.66 / len(sessions)
    for ax, metric, title in zip(axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro-F1")):
        for i, (name, stats) in enumerate(sessions):
            values = [stats["models"][key]["test"][metric] for key in MODEL_NAMES]
            positions = [j + (i - (len(sessions) - 1) / 2) * width for j in x]
            bars = ax.bar(positions, values, width, label=name, color=COLOURS[i])
            ax.bar_label(bars, labels=[f"{value:.1%}" for value in values], fontsize=9, padding=3)
        ax.set(title=title, ylim=(0, 1.12))
        ax.set_xticks(x, MODEL_NAMES.values())
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    axes[1].legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle(f"{symbol} model scores on each session's own holdout")
    fig.savefig(output / "model_scores.png", dpi=200)
    plt.close(fig)

    fig, axs = plt.subplots(
        1, len(sessions), squeeze=False, figsize=(4.1 * len(sessions) + 0.55, 4.2),
        layout="constrained",
    )
    for ax, (name, stats) in zip(axs[0], sessions):
        classes = [label.title() for label in stats["class_order"]]
        counts = stats["models"]["mlp_8_relu"]["test"]["confusion_matrix"]
        shares = [[count / sum(row) if sum(row) else 0 for count in row] for row in counts]
        heat = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
        for i, row in enumerate(counts):
            for j, count in enumerate(row):
                share = shares[i][j]
                pct = f"{share:.1%}" if sum(row) else "n/a"
                ax.text(j, i, f"{count:,}\n{pct}", ha="center", va="center",
                        color="white" if share > 0.60 else "#173450", fontsize=10)
        ax.set(
            title=f"{name}  |  n = {stats['splits']['test']['rows']:,}",
            xlabel="Predicted class", ylabel="Actual class",
        )
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
    fig.colorbar(heat, ax=axs.ravel().tolist(), shrink=0.8, format=PercentFormatter(1))
    fig.suptitle(f"{symbol} neural model confusion matrices")
    fig.savefig(output / "mlp_confusion.png", dpi=200)
    plt.close(fig)

    window_quotes = [
        q for q in read_snapshots(quotes)
        if start_ns <= q.timestamp < end_ns and q.best_bid is not None and q.best_ask is not None
    ]
    seconds = [(q.timestamp - start_ns) / 1e9 for q in window_quotes]
    fig, ax = plt.subplots(figsize=(8.6, 3.7), layout="constrained")
    ax.step(seconds, [q.best_bid / 10_000 for q in window_quotes], where="post",
            color=COLOURS[0], lw=0.85, label="Best bid")
    ax.step(seconds, [q.best_ask / 10_000 for q in window_quotes], where="post",
            color=COLOURS[1], lw=0.85, label="Best ask")
    for split in ("validation", "test"):
        boundary = (result["splits"][split]["first_timestamp_ns"] - start_ns) / 1e9
        ax.axvline(boundary, ls="--", lw=0.85, color="#575F68", alpha=0.7)
        ax.text(boundary, 0.98, f" {split.title()}", transform=ax.get_xaxis_transform(),
                va="top", fontsize=8, color="#404750")
    ax.set(
        title=f"{symbol} Nasdaq top of book  |  {session}, {window} ET",
        xlabel="Seconds from window start", ylabel="Price (USD)",
        xlim=(0, (end_ns - start_ns) / 1e9),
    )
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.grid(axis="y", alpha=0.2)
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(output / "order_book.png", dpi=200)
    plt.close(fig)
