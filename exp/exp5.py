"""Section 7.3: worst-case VaR (Figure 2) and Choquet ES (Figure C.8) under KL, Wasserstein and moment ambiguity."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import gaussian_samples, piecewise_linear_loss
from src import config
from src.ambiguity_var import (empirical_var, kl_choquet_es, kl_worst_var, loss_at, moment_choquet_es,
                               moment_worst_var, wasserstein_choquet_es, wasserstein_worst_var)
from src.reporting import RESULTS_DIR, save_table

ES_EPS_GRID = sorted(set(config.EXP5_EPS_GRID) | set(config.EXP5_EPS_GRID_ES))


def run(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Worst-case VaR and Choquet ES tables (rows indexed by sample size N and radius eps)."""
    rng = np.random.RandomState(seed)
    a, b = piecewise_linear_loss(rng)
    alpha = config.EXP5_ALPHA
    var_rows, es_rows = [], []
    for n in config.EXP5_SAMPLE_SIZES:
        x = gaussian_samples(rng, n)
        values = loss_at(a, b, x)
        saa, mom = empirical_var(values, alpha), moment_worst_var(values, alpha)
        for eps in config.EXP5_EPS_GRID:
            var_rows.append({"N": n, "eps": eps, "empirical": saa, "kl": kl_worst_var(values, alpha, eps),
                             "wasserstein": wasserstein_worst_var(a, b, x, alpha, eps), "moment": mom})
        es_emp = kl_choquet_es(values, alpha, 0.0)
        es_mom = moment_choquet_es(values, alpha)
        for eps in ES_EPS_GRID:
            es_rows.append({"N": n, "eps": eps, "empirical": es_emp, "kl": kl_choquet_es(values, alpha, eps),
                            "wasserstein": wasserstein_choquet_es(a, b, x, alpha, eps), "moment": es_mom})
    return pd.DataFrame(var_rows), pd.DataFrame(es_rows)


def sensitivity() -> pd.DataFrame:
    """Dispersion of the Figure 2 quantities over independent random loss functions and samples
    (the paper does not specify the coefficient distribution or seed); rows indexed by N and eps."""
    parts = [run_var(seed) for seed in config.EXP5_SENSITIVITY_SEEDS]
    all_runs = pd.concat(parts)
    grouped = all_runs.groupby(["N", "eps"])[["empirical", "kl", "wasserstein", "moment"]]
    out = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std")).reset_index()
    return out


def run_var(seed: int) -> pd.DataFrame:
    """Figure 2 table (worst-case VaR) for one random draw of the loss function and samples."""
    return run(seed)[0]


def plot(table: pd.DataFrame, ylabel: str, title: str, name: str) -> None:
    fig, axes = plt.subplots(1, len(config.EXP5_SAMPLE_SIZES), figsize=(14, 3.4), sharey=True)
    for ax, (n, g) in zip(axes, table.groupby("N")):
        for col, style in (("kl", "-o"), ("wasserstein", "-s"), ("moment", "--"), ("empirical", ":")):
            ax.plot(g["eps"], g[col], style, ms=3, label=col)
        ax.set(title=f"N = {n}", xlabel="radius eps")
    axes[0].set_ylabel(ylabel)
    axes[0].legend(fontsize=7)
    fig.suptitle(title)
    fig.savefig(RESULTS_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    var_table, es_table = run(config.EXP5_SEED)
    save_table(var_table, "fig2_exp5")
    save_table(es_table, "figC8_exp5")
    save_table(sensitivity(), "fig2_exp5_sensitivity")
    plot(var_table, "worst-case VaR", "Figure 2: worst-case VaR (alpha=0.1, p=2)", "fig2_exp5")
    plot(es_table, "Choquet ES", "Figure C.8: Choquet ES (alpha=0.1, p=2)", "figC8_exp5")
    print(var_table.round(3).to_string(index=False))
    print(es_table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
