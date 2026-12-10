"""Output helpers: aggregate tables and static allocation figures written to results/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def save_table(table: pd.DataFrame, name: str) -> Path:
    """Write an aggregate table (rows indexed by configuration, never by date) to results/<name>.csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    table.to_csv(path, index=False)
    return path


def plot_allocation(
    intervals: list[list[tuple[float, float]]], x_star: float, title: str, name: str, xlabel: str = "state"
) -> Path:
    """Allocation rectangles per agent on [0, 1] with a dashed vertical line at x* (Figures C.2-C.6)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 1.0 + 0.5 * len(intervals)))
    colors = plt.cm.tab10.colors
    for i, segs in enumerate(intervals):
        ax.broken_barh([(lo, hi - lo) for lo, hi in segs], (i - 0.4, 0.8), color=colors[i % 10], label=f"Agent {i + 1}")
    ax.axvline(x_star, color="red", linestyle="--", label=f"x* = {x_star:.2f}")
    ax.set_yticks(range(len(intervals)), [f"Agent {i + 1}" for i in range(len(intervals))])
    ax.set_xlabel(xlabel)
    ax.set_xlim(0, 1)
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=7, ncol=3)
    path = RESULTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path
