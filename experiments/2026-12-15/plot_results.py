"""Reproduce the interim figures from the saved QQQ results without refitting."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter, FormatStrFormatter

RESULTS = Path(__file__).resolve().parents[2] / "results"
OUT = RESULTS / "2026-12-15/interim-figures"
OUT.mkdir(parents=True, exist_ok=True)
JAN = RESULTS / "qqq_2020-01-30"
CROSS = RESULTS / "2026-12-13/qqq-cross-session"
BLUE, ORANGE, INK = "#005A79", "#B14918", "#162F3C"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#80919A", "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True,
    "axes.labelpad": 3, "xtick.major.size": 3, "ytick.major.size": 3,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=360, bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


def windows(run):
    quotes = JAN / "quotes.csv"
    assert hashlib.sha256(quotes.read_bytes()).hexdigest() == run["input"]["sha256"]
    start = run["splits"]["validation"]["first_timestamp_ns"]
    boundary = run["splits"]["test"]["first_timestamp_ns"]
    end = run["settings"]["end_ns"]
    with quotes.open(encoding="utf-8-sig") as stream:
        points = [(int(r["timestamp_ns"]), int(r["mid_price_x2"]) / 20000)
                  for r in csv.DictReader(stream) if start <= int(r["timestamp_ns"]) < end]
    times, prices = map(np.array, zip(*points))
    fig, ax = plt.subplots(figsize=(6.15, 2.45))
    origin = 34320000000000
    x = (times - origin) / 1e9
    split = (boundary - origin) / 1e9
    ax.axvline(split, color="#616E74", ls="--", lw=0.9)
    for mask, name, colour in [(times < boundary, "Validation", BLUE), (times >= boundary, "Test", ORANGE)]:
        xs, ys = x[mask], prices[mask]
        change = ys[-1] - ys[0]
        print(name, ys[0], ys[-1], change)
        ax.step(xs, ys, where="post", color=colour, lw=1)
        ax.text((xs[0] + xs[-1]) / 2, 0.95, f"{name}  {change:+.2f} USD",
                ha="center", va="top", color=colour, weight="bold", transform=ax.get_xaxis_transform())
    ax.set(xlim=(x[0], x[-1]), ylabel="QQQ midpoint (USD)", xlabel="Time on 30 January 2020 (ET)")
    ax.set_ylim(prices.min() - 0.03, prices.max() + 0.13)
    ticks = np.arange(0, 45, 10)
    ax.set_xticks(ticks, [f"09:32:{t:02}" for t in ticks])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(axis="y", color="#DEE6EA", lw=.7)
    save(fig, "01_january_midpoint.png")


def confusion(run):
    fig, axes = plt.subplots(1, 2, figsize=(6.05, 1.94))
    fig.subplots_adjust(wspace=.34)
    cmap = LinearSegmentedColormap.from_list("recall", ["#F1F6F7", "#65B1BC", "#004660"])
    labels = ["Down", "Flat", "Up"]
    assert run["classes"] == [s.lower() for s in labels]
    for ax, key, name in zip(axes, ["mlp_8_relu", "mlp_weighted"], ["Unweighted MLP", "Weighted MLP"]):
        counts = np.array(run["models"][key]["later_session"]["confusion_matrix"])
        assert counts.sum(axis=1).tolist() == [3317, 32800, 3539]
        ratios = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(ratios, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        for (i, j), value in np.ndenumerate(ratios):
            ax.text(j, i, f"{100*value:.1f}%", ha="center", va="center",
                    color="white" if value > .64 else "#091E26", weight="bold" if i == j else "normal")
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels)
        ax.set_xlabel("Predicted class")
        ax.set_title(name, fontsize=10.5, weight="bold")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Actual class")
    save(fig, "02_qqq_confusion.png")


def gate(run):
    fig, ax = plt.subplots(figsize=(6.1, 2.28))
    gate_data = run["gate"]
    for key, colour, marker, label in [
        ("validation", BLUE, "o", "December validation"),
        ("later_session", ORANGE, "s", "January evaluation")
    ]:
        rows = gate_data[key]
        ax.plot([r["coverage"] for r in rows], [r["hit_rate"] for r in rows],
                marker=marker, markersize=4.3, color=colour, label=label, lw=1.5)
        point = next(r for r in rows if r["threshold"] == gate_data["selected_threshold"])
        x, y = point["coverage"], point["hit_rate"]
        ax.scatter(x, y, s=110, facecolor="none", edgecolor=colour, lw=1.3, zorder=4)
        ax.annotate(f"{y:.2%}", (x, y), xytext=(7, 3), textcoords="offset points",
                    color=colour, weight="bold", fontsize=9)
    ax.set(xlim=(0, .625), ylim=(.11,.345), xlabel="Coverage of all examples", ylabel="Directional hit rate")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(frameon=False, loc="upper right", fontsize=8.8, borderpad=.15)
    ax.grid(color="#DFE6E8", lw=.6)
    save(fig, "03_coverage_hit_rate.png")


if __name__ == "__main__":
    windows(json.loads((JAN / "metrics.json").read_text()))
    comparison = json.loads((CROSS / "metrics.json").read_text())
    confusion(comparison)
    gate(comparison)
