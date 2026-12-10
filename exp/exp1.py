"""Section 7.1, Example 3: MILP-based optimal risk sharing with finite ambiguity sets (Table 1, Table C.1, Figures C.2-C.3)."""

import argparse

import numpy as np
import pandas as pd

from data.generate_synthetic import loss_values, paper_simplex_vectors, random_simplex_vectors
from src import config
from src.milp_sharing import allocation_intervals, allocation_risk, solve_atomless_milp
from src.quantiles import initial_risk
from src.reporting import plot_allocation, save_table

CONFIGS = config.EXP1_CONFIGS_N2 + config.EXP1_CONFIGS_N5


def run_config(vectors: np.ndarray, alphas: tuple[float, ...], model: str) -> dict:
    """Initial risk, post-sharing risk (MILP) and reduction for one loss model and VaR configuration."""
    n = len(alphas)
    values = loss_values(model)
    prob_sets = vectors[:n]  # p~ = p * P(B_j) with P(B_j) = 1/m
    sol = solve_atomless_milp(values, prob_sets, alphas)
    initial = initial_risk(values, prob_sets, alphas)
    total, _ = allocation_risk(values, prob_sets, alphas, sol["s"], sol["x_star"])
    assert abs(total - sol["x_star"]) < 1e-6, "allocation must attain the MILP optimum"
    return {"initial": initial, "post": sol["x_star"], "reduction": 1.0 - sol["x_star"] / initial, "sol": sol}


def table1() -> pd.DataFrame:
    """Table 1 with the density vectors generated with RandomState(42); saves allocation figures for DU."""
    vectors = paper_simplex_vectors()
    rows = []
    for alphas in CONFIGS:
        for model in ("DU", "DP"):
            r = run_config(vectors, alphas, model)
            rows.append({"n": len(alphas), "alphas": str(alphas), "model": model, "initial": r["initial"],
                         "post": r["post"], "reduction": r["reduction"]})
            if model == "DU":
                tag = f"n{len(alphas)}_" + "_".join(str(a) for a in alphas)
                iv = allocation_intervals(r["sol"]["s"], loss_values("DU"), r["post"])
                plot_allocation(iv, r["post"], f"Optimal allocation, alphas={alphas}", f"figC2_C3_alloc_{tag}")
    return pd.DataFrame(rows)


def tableC1(n_sim: int) -> pd.DataFrame:
    """Mean and standard deviation over n_sim random regenerations of all ambiguity sets (Table C.1)."""
    rng = np.random.RandomState(config.SEED)
    acc: dict[tuple, list] = {(a, m): [] for a in CONFIGS for m in ("DU", "DP")}
    for _ in range(n_sim):
        vectors = random_simplex_vectors(5, rng)
        for (alphas, model) in acc:
            r = run_config(vectors, alphas, model)
            acc[(alphas, model)].append([r["initial"], r["post"], r["reduction"]])
    rows = []
    for (alphas, model), vals in acc.items():
        v = np.array(vals)
        rows.append({"n": len(alphas), "alphas": str(alphas), "model": model,
                     "initial_mean": v[:, 0].mean(), "initial_std": v[:, 0].std(ddof=1),
                     "post_mean": v[:, 1].mean(), "post_std": v[:, 1].std(ddof=1),
                     "reduction_mean": v[:, 2].mean(), "reduction_std": v[:, 2].std(ddof=1), "n_sim": n_sim})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="paper configuration (100 simulations)")
    parser.add_argument("--n-sim", type=int, default=None)
    args = parser.parse_args()
    t1 = table1()
    save_table(t1, "table1_exp1")
    print(t1.round(4).to_string(index=False))
    n_sim = args.n_sim or config.EXP1_N_SIMULATIONS
    tc1 = tableC1(n_sim)
    save_table(tc1, "tableC1_exp1")
    print(tc1.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
