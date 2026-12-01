"""Rebuild the chart and case-level summaries from the recorded evidence."""
import csv
import json
from pathlib import Path

from .traces import gap_series, marker, summarize, window_result


def build(folder: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(line) for line in (folder / "trials.jsonl").read_text().splitlines()]
    if not rows:
        raise ValueError("No trials recorded.")
    table = summarize(rows)
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    budgets = sorted({row["budget"] for row in rows})
    fig, axes = plt.subplots(len(budgets), 1, figsize=(8.2, 2.9 * len(budgets) + 0.8),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    colors = {"alone": "#405166", "short": "#15867a", "long": "#c45126"}
    for (axis,), budget in zip(axes, budgets):
        subset = [r for r in rows if r["budget"] == budget and window_result(r)]
        for case, color in colors.items():
            candidates = [r for r in subset if r["case"] == case]
            if not candidates:
                continue
            # Show the first valid paired repeat; the CSV summarizes all valid repeats.
            row = min(candidates, key=lambda r: r["repeat"])
            before = sum(at <= marker(row) for at, _ in row["a"]["events"])
            gaps = gap_series(row)
            xy = [(i + 2 - before, gap) for i, (_, _, gap) in enumerate(gaps)
                  if -6 <= i + 2 - before <= 16]
            if xy:
                x, y = zip(*xy)
                axis.plot(x, y, marker=".", lw=1.5, color=color,
                          label=f"{case} (repeat {row['repeat']})")
        axis.axvline(0.5, color="#888888", linestyle="--", lw=1)
        axis.set_title(f"Step budget {budget} tokens", loc="left", fontsize=11)
        axis.set_ylabel("A event gap (ms)")
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=.2)
        if subset:
            axis.legend(frameon=False, ncols=3, fontsize=8)
    axes[-1, 0].set_xlabel("A output event relative to B dispatch (alone: trigger event)")
    fig.suptitle(f"Streaming gaps  |  {rows[0]['backend']}", fontsize=14)
    fig.savefig(folder / "gaps.png", dpi=155)
    plt.close(fig)
    return table
