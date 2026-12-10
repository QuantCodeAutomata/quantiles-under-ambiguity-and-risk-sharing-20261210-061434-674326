"""Appendix C.3: Choquet ES risk sharing under KL ambiguity (Table C.4, Figure C.7; Propositions 9 and 16)."""

import matplotlib.pyplot as plt
import pandas as pd

from data.generate_synthetic import loss_values
from src import config
from src.kl_sharing import choquet_es_sharing_kl
from src.reporting import RESULTS_DIR, save_table

CONFIGS = config.EXP1_CONFIGS_N2 + config.EXP1_CONFIGS_N5


def tableC4() -> pd.DataFrame:
    """SAA (eps = 0) and KL (eps = KL_EPS) Choquet ES: initial / post-sharing risk and reduction."""
    rows = []
    for alphas in CONFIGS:
        for model in ("DU", "DP"):
            values = loss_values(model)
            row = {"n": len(alphas), "alphas": str(alphas), "model": model}
            for tag, eps in (("saa", 0.0), ("kl", config.KL_EPS)):
                r = choquet_es_sharing_kl(values, alphas, eps)
                row.update({f"initial_{tag}": r["initial"], f"post_{tag}": r["post"], f"reduction_{tag}": r["reduction"]})
            rows.append(row)
    return pd.DataFrame(rows)


def figureC7() -> pd.DataFrame:
    """Homogeneous agents (alpha = 0.1), DU: initial and post-sharing Choquet ES versus n."""
    values = loss_values("DU")
    rows = []
    for eps in config.HOMOGENEOUS_EPS_GRID:
        for n in config.HOMOGENEOUS_N_RANGE:
            r = choquet_es_sharing_kl(values, (config.HOMOGENEOUS_ALPHA,) * n, eps)
            rows.append({"eps": eps, "n": n, "initial": r["initial"], "post": r["post"], "reduction": r["reduction"]})
    return pd.DataFrame(rows)


def plot_figureC7(fig: pd.DataFrame) -> None:
    f, ax = plt.subplots(figsize=(6, 4))
    for eps, g in fig.groupby("eps"):
        ax.plot(g["n"], g["initial"], "o", ms=5, label=f"initial, eps={eps}")
        ax.plot(g["n"], g["post"], "-", label=f"post-sharing, eps={eps}")
    ax.set(xlabel="number of agents n", ylabel="Choquet ES", title="Figure C.7: homogeneous agents (DU, alpha=0.1)")
    ax.legend(fontsize=6)
    f.savefig(RESULTS_DIR / "figC7_exp4.png", dpi=130, bbox_inches="tight")
    plt.close(f)


def main() -> None:
    t = tableC4()
    save_table(t, "tableC4_exp4")
    print(t.round(4).to_string(index=False))
    f7 = figureC7()
    save_table(f7, "figC7_exp4")
    plot_figureC7(f7)
    print(f7.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
