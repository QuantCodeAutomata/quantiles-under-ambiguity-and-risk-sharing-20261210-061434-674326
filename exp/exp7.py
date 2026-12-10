"""Section 8: risk sharing of S&P 500 losses among four agents (Tables 3-4; allocations of Figure C.13)."""

import time

import numpy as np
import pandas as pd

from data.data_loader import load_ohlcv
from src import config
from src.kl_sharing import choquet_es_sharing_kl, quantile_sharing_kl
from src.milp_sharing import discrete_allocation_risk, solve_discrete_sharing
from src.quantiles import worst_case_var
from src.reporting import plot_allocation, save_table
from src.sp500_sharing import build_ambiguity_sets, log_losses, make_grid, randomized_losses, total_loss


def load_losses() -> pd.Series:
    """Daily log losses of the S&P 500 proxy over the paper's sample period."""
    bars, meta = load_ohlcv([config.SP_TICKER], config.SP_START, config.SP_END)
    print(f"{config.SP_TICKER}: {len(bars)} bars, {bars['date'].min().date()} to {bars['date'].max().date()}, "
          f"data_source={meta['ticker_details'][0]['data_source']}, failed={meta['failed']}")
    close = bars.set_index("date")["close"]
    return log_losses(close)


def table3(losses: pd.Series) -> pd.DataFrame:
    """Worst-case quantile sharing on the 700-point grid (problem (C.2)); returns Table 3 rows."""
    grid = make_grid()
    values = total_loss(grid)
    sets = build_ambiguity_sets(losses, grid)
    print("ambiguity set sizes:", [len(s) for s in sets])
    rows = []
    for alphas in config.SP_TABLE3_CONFIGS:
        t0 = time.time()
        n = len(alphas)
        initial = float(sum(worst_case_var(values / n, sets[i], alphas[i]) for i in range(n)))
        sol = solve_discrete_sharing(values, sets, alphas, search="binary", solver=config.SP_SOLVER)
        total = discrete_allocation_risk(values, sets, alphas, sol["owner"], sol["x_star"])
        assert abs(total - sol["x_star"]) < 1e-6, "allocation must attain the optimum"
        rows.append({"alphas": str(alphas), "initial": initial, "post": sol["x_star"],
                     "reduction": 1 - sol["x_star"] / initial, "l_star": sol["l_star"]})
        print(rows[-1], f"{time.time() - t0:.1f}s")
        if alphas[0] == 0.05:
            iv = [[(g - 0.5 * (grid[1] - grid[0]), g + 0.5 * (grid[1] - grid[0]))
                   for g, o, t in zip(grid, sol["owner"], sol["tail_mask"]) if o == i and t] for i in range(n)]
            plot_allocation(iv, float(np.log(1 / (1 - sol["x_star"]))), "Allocation of tail states, alphas=0.05",
                            "figC13_alloc_alpha0.05", xlabel="log loss L (cells of the 700-point grid)")
    return pd.DataFrame(rows)


def table4(losses: pd.Series) -> pd.DataFrame:
    """KL ambiguity around the randomized pooled empirical law: Choquet quantiles and Choquet ES."""
    x = total_loss(randomized_losses(losses.values))
    rows = []
    for alphas in config.SP_TABLE4_CONFIGS:
        for eps in config.SP_TABLE4_EPS:
            q = quantile_sharing_kl(x, alphas, eps)
            e = choquet_es_sharing_kl(x, alphas, eps)
            rows.append({"alphas": str(alphas), "eps": eps,
                         "q_initial": q["initial"], "q_post": q["post"], "q_reduction": q["reduction"],
                         "es_initial": e["initial"], "es_post": e["post"], "es_reduction": e["reduction"]})
            print(rows[-1])
    return pd.DataFrame(rows)


def main() -> None:
    losses = load_losses()
    save_table(table3(losses), "table3_exp7")
    save_table(table4(losses), "table4_exp7")


if __name__ == "__main__":
    main()
