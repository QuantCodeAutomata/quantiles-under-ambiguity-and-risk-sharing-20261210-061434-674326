"""Risk sharing of S&P 500 losses among four agents with heterogeneous ambiguity sets (Section 8).

Losses L_t = -log(1 + r_t); total loss X = 1 - exp(-L). Agents' measures are estimated per window,
discretised on a common grid of the log loss, and shared with the discrete method of Appendix C.2.
"""

import numpy as np
import pandas as pd
from scipy import stats

from src import config


def log_losses(close: pd.Series) -> pd.Series:
    """Daily log losses L_t = -log(1 + r_t) = -log(P_t / P_{t-1}) indexed by date (Sec. 8)."""
    if (close <= 0).any():
        raise ValueError("prices must be positive")
    return -np.log(close / close.shift(1)).dropna()


def total_loss(log_loss: np.ndarray) -> np.ndarray:
    """X = 1 - exp(-L): loss from investing one dollar (Sec. 8)."""
    return 1.0 - np.exp(-np.asarray(log_loss, dtype=float))


def make_grid(
    n_points: int = config.SP_GRID_POINTS, low: float = config.SP_GRID_LOW, high: float = config.SP_GRID_HIGH
) -> np.ndarray:
    """Equally spaced grid points of the log loss in [low, high] (Sec. 8: 700 points in [-0.15, 0.15])."""
    return np.linspace(low, high, n_points)


def _cell_edges(grid: np.ndarray) -> np.ndarray:
    """Interior cell boundaries: midpoints between neighbouring grid points."""
    return 0.5 * (grid[1:] + grid[:-1])


def empirical_on_grid(sample: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Empirical distribution of `sample` on the grid; observations are assigned to their cell and
    those outside the grid range to the boundary cells."""
    idx = np.searchsorted(_cell_edges(grid), sample)
    return np.bincount(idx, minlength=len(grid)) / len(sample)


def fitted_on_grid(sample: np.ndarray, grid: np.ndarray, family: str) -> np.ndarray:
    """Normal or Student-t distribution fitted by maximum likelihood (loc, scale, df free), with the
    cell masses obtained by integrating the fitted density over the grid cells (Sec. 8, agent 4)."""
    if family == "normal":
        dist = stats.norm(*stats.norm.fit(sample))
    elif family == "t":
        dist = stats.t(*stats.t.fit(sample))
    else:
        raise ValueError("family must be 'normal' or 't'")
    cdf = np.r_[0.0, dist.cdf(_cell_edges(grid)), 1.0]
    return np.diff(cdf)


def build_ambiguity_sets(losses: pd.Series, grid: np.ndarray) -> list[np.ndarray]:
    """Ambiguity sets P_1..P_4 of Section 8 as arrays (N_i, m) of probabilities on the grid.

    Agent 1: 5-year windows (2); agent 2: 2-year windows (5); agent 3: 1-year windows (10);
    agent 4: normal and t fits to each calendar year (20). Windows are calendar blocks counted from
    the first year of the sample.
    """
    years = losses.index.year
    first, last = int(years.min()), int(years.max())
    sets = []
    for width in config.SP_AGENT_WINDOWS_YEARS:
        rows = [
            empirical_on_grid(losses.values[(years >= y) & (years < y + width)], grid)
            for y in range(first, last + 1, width)
        ]
        sets.append(np.array(rows))
    yearly = [losses.values[years == y] for y in range(first, last + 1)]
    sets.append(np.array([fitted_on_grid(s, grid, fam) for s in yearly for fam in ("normal", "t")]))
    return sets


def randomized_losses(log_loss: np.ndarray, seed: int = config.SP_SEED) -> np.ndarray:
    """Log losses with independent uniform jitter, making the empirical law atomless (Sec. 8, 'potential
    randomization'); the jitter half-width is not specified in the paper."""
    rng = np.random.RandomState(seed)
    w = config.SP_RANDOMIZATION_WIDTH
    return np.asarray(log_loss, dtype=float) + rng.uniform(-w, w, size=len(log_loss))
