"""Appendix C.2, Example C.2: discrete-state optimal risk sharing (Tables C.2-C.3, Figures C.5-C.6)."""

import argparse

import numpy as np
import pandas as pd

from data.generate_synthetic import loss_values, paper_simplex_vectors, random_simplex_vectors
from src import config
from src.milp_sharing import discrete_allocation_risk, solve_discrete_sharing
from src.quantiles import initial_risk
from src.reporting import plot_allocation, save_table

CONFIGS = config.EXP6_CONFIGS


def run_config(vectors: np.ndarray, alphas: tuple[float, ...], model: str) -> dict:
    """Initial risk, post-sharing risk (threshold enumeration with binary feasibility) and reduction."""
    values = loss_values(model)
    prob_sets = list(vectors[: len(alphas)])
    sol = solve_discrete_sharing(values, prob_sets, alphas, search="enumerate")
    initial = initial_risk(values, np.array(prob_sets), alphas)
    total = discrete_allocation_risk(values, prob_sets, alphas, sol["owner"], sol["x_star"])
    assert abs(total - sol["x_star"]) < 1e-6, "allocation must attain the optimum"
    return {"initial": initial, "post": sol["x_star"], "reduction": 1.0 - sol["x_star"] / initial, "sol": sol}


def tableC2() -> pd.DataFrame:
    """Table C.2 with the density vectors of Example 3 (RandomState(42)); allocation figures for DU."""
    vectors = paper_simplex_vectors()
    rows = []
    for alphas in CONFIGS:
        for model in ("DU", "DP"):
            r = run_config(vectors, alphas, model)
            rows.append({"n": len(alphas), "alphas": str(alphas), "model": model, "initial": r["initial"],
                         "post": r["post"], "reduction": r["reduction"]})
            if model == "DU":
                values = loss_values("DU")
                owner = r["sol"]["owner"]
                iv = [[(v - 0.5 / config.CELLS_M, v + 0.5 / config.CELLS_M)
                       for v, o, t in zip(values, owner, r["sol"]["tail_mask"]) if o == i and t]
                      for i in range(len(alphas))]
                tag = f"n{len(alphas)}_" + "_".join(str(a) for a in alphas)
                plot_allocation(iv, r["post"], f"Discrete allocation, alphas={alphas}", f"figC5_C6_alloc_{tag}",
                                xlabel="atom omega_j (block of width 1/m)")
    return pd.DataFrame(rows)


def tableC3(n_sim: int) -> pd.DataFrame:
    """Mean and standard deviation over n_sim random regenerations of all measures (Table C.3)."""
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
    parser.add_argument("--n-sim", type=int, default=config.EXP6_N_SIMULATIONS)
    args = parser.parse_args()
    t2 = tableC2()
    save_table(t2, "tableC2_exp6")
    print(t2.round(4).to_string(index=False))
    t3 = tableC3(args.n_sim)
    save_table(t3, "tableC3_exp6")
    print(t3.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
