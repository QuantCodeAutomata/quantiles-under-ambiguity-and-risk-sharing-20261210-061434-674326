"""Section 7.2: risk sharing under KL ambiguity for worst-case quantiles (Table 2, Figure 1; Proposition 15)."""

import matplotlib.pyplot as plt
import pandas as pd

from data.generate_synthetic import loss_values
from src import config
from src.kl_sharing import quantile_sharing_kl
from src.reporting import RESULTS_DIR, save_table

CONFIGS = config.EXP1_CONFIGS_N2 + config.EXP1_CONFIGS_N5


def table2() -> pd.DataFrame:
    """SAA (eps = 0) and KL (eps = KL_EPS) initial / post-sharing risk and reduction for DU and DP."""
    rows = []
    for alphas in CONFIGS:
        for model in ("DU", "DP"):
            values = loss_values(model)
            row = {"n": len(alphas), "alphas": str(alphas), "model": model}
            for tag, eps in (("saa", 0.0), ("kl", config.KL_EPS)):
                r = quantile_sharing_kl(values, alphas, eps)
                row.update({f"initial_{tag}": r["initial"], f"post_{tag}": r["post"], f"reduction_{tag}": r["reduction"]})
            rows.append(row)
    return pd.DataFrame(rows)


def figure1() -> pd.DataFrame:
    """Homogeneous agents (alpha = 0.1), DU: initial n*VaR_beta(X/n), post VaR_{n beta}(X), reduction vs n."""
    values = loss_values("DU")
    rows = []
    for eps in config.HOMOGENEOUS_EPS_GRID:
        for n in config.HOMOGENEOUS_N_RANGE:
            r = quantile_sharing_kl(values, (config.HOMOGENEOUS_ALPHA,) * n, eps)
            rows.append({"eps": eps, "n": n, "beta": r["betas"][0], "initial": r["initial"], "post": r["post"],
                         "reduction": r["reduction"]})
    return pd.DataFrame(rows)


def plot_figure1(fig1: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for eps, g in fig1.groupby("eps"):
        axes[0].plot(g["n"], g["initial"], "--o", ms=3, label=f"initial, eps={eps}")
        axes[0].plot(g["n"], g["post"], "-s", ms=3, label=f"post-sharing, eps={eps}")
        axes[1].plot(g["n"], 100 * g["reduction"], "-o", ms=3, label=f"eps={eps}")
    axes[0].set(xlabel="number of agents n", ylabel="VaR", title="Figure 1: initial and post-sharing VaR (DU, alpha=0.1)")
    axes[1].set(xlabel="number of agents n", ylabel="reduction (%)", title="Percentage reduction")
    axes[0].legend(fontsize=6)
    axes[1].legend(fontsize=7)
    fig.savefig(RESULTS_DIR / "fig1_exp3.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t2 = table2()
    save_table(t2, "table2_exp3")
    print(t2.round(4).to_string(index=False))
    f1 = figure1()
    save_table(f1, "fig1_exp3")
    plot_figure1(f1)
    print(f1.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
