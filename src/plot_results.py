"""Create publication-style exploratory plots from evaluation.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No evaluation rows found in {path}")
    return rows


def parse_bool(value: str) -> bool:
    return str(value).strip().casefold() in {"true", "1", "yes"}


def make_plots(input_path: Path, output_dir: Path) -> tuple[Path, Path]:
    rows = load_rows(input_path)
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        position = int(row["position"])
        grouped.setdefault(position, []).append(row)

    positions = sorted(grouped)
    counts = [len(grouped[position]) for position in positions]
    correct = [
        sum(parse_bool(row["answer_correct"]) for row in grouped[position])
        for position in positions
    ]
    accuracy = [100 * value / count for value, count in zip(correct, counts)]

    # Wilson intervals are calculated and stored by evaluate.py. Recompute here
    # so this plot can also be regenerated from a trial-level CSV alone.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate import wilson_interval

    lower = []
    upper = []
    for successes, trials in zip(correct, counts):
        lo, hi = wilson_interval(successes, trials)
        lower.append(100 * lo)
        upper.append(100 * hi)
    yerr = [
        [max(0.0, value - lo) for value, lo in zip(accuracy, lower)],
        [max(0.0, hi - value) for value, hi in zip(accuracy, upper)],
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    accuracy_path = output_dir / "accuracy_by_position.png"
    latency_path = output_dir / "response_time_by_position.png"

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.errorbar(
        positions,
        accuracy,
        yerr=yerr,
        marker="o",
        linewidth=2,
        capsize=5,
    )
    for x, y, n, k in zip(positions, accuracy, counts, correct):
        ax.annotate(f"{k}/{n}", (x, y), xytext=(0, 9), textcoords="offset points", ha="center")
    ax.set_title("Answer accuracy by relevant-document position")
    ax.set_xlabel("Position of the relevant document (1-based)")
    ax.set_ylabel("Answer accuracy (%)")
    ax.set_xticks(positions)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.text(
        0.01,
        -0.22,
        "Points show observed accuracy; bars show 95% Wilson intervals.",
        transform=ax.transAxes,
        fontsize=8.5,
    )
    fig.tight_layout()
    fig.savefig(accuracy_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    latencies_by_position = [
        [
            float(row["response_seconds"])
            for row in grouped[position]
            if row.get("response_seconds") not in ("", None)
        ]
        for position in positions
    ]

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.boxplot(latencies_by_position, tick_labels=[str(position) for position in positions], showmeans=True)
    ax.set_title("Response-time distribution by relevant-document position")
    ax.set_xlabel("Position of the relevant document (1-based)")
    ax.set_ylabel("Response time (seconds)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.text(
        0.01,
        -0.22,
        "Boxes show the interquartile range; centre lines show medians; triangles show means.",
        transform=ax.transAxes,
        fontsize=8.5,
    )
    fig.tight_layout()
    fig.savefig(latency_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return accuracy_path, latency_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot position-experiment evaluation results.")
    parser.add_argument("--input", type=Path, default=Path("results/evaluation.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    accuracy_path, latency_path = make_plots(args.input, args.output_dir)
    print(f"Created: {accuracy_path}")
    print(f"Created: {latency_path}")


if __name__ == "__main__":
    main()
