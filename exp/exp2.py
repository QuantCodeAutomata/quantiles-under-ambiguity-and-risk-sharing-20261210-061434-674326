"""Example C.1 / Proposition B.1: tail-event structure of the optimal allocation under monotone likelihood ratio (Figure C.4)."""

import numpy as np
import pandas as pd

from data.generate_synthetic import loss_values, paper_simplex_vectors, sort_for_monotone_likelihood_ratio
from src import config
from src.milp_sharing import allocation_intervals, allocation_risk, solve_atomless_milp
from src.reporting import plot_allocation, save_table

N_AGENTS = 3


def is_tail_event(segments: list[tuple[float, float]], tol: float = 1e-9) -> bool:
    """True if the agent's region is a single upper interval [omega_1, 1] of the ordered state space."""
    return len(segments) == 1 and abs(segments[0][1] - 1.0) < tol


def solve(alphas: tuple[float, ...], model: str) -> dict:
    """MILP solution and allocation intervals for the sorted densities of Example C.1.

    Agent 1 takes the last part of every cell it shares (the within-cell realisation of U is arbitrary),
    so that its region is read as a subset of the ordered state space.
    """
    values = loss_values(model)
    prob_sets = sort_for_monotone_likelihood_ratio(paper_simplex_vectors(N_AGENTS))
    sol = solve_atomless_milp(values, prob_sets, alphas)
    order = [1, 2, 0]
    iv_ordered = allocation_intervals(sol["s"][order], values, sol["x_star"])
    intervals = [None] * N_AGENTS
    for pos, agent in enumerate(order):
        intervals[agent] = iv_ordered[pos]
    total, _ = allocation_risk(values, prob_sets, alphas, sol["s"], sol["x_star"])
    assert abs(total - sol["x_star"]) < 1e-6
    return {"x_star": sol["x_star"], "intervals": intervals}


def main() -> None:
    rows = []
    for alphas in config.EXP2_CONFIGS:
        res = {m: solve(alphas, m) for m in ("DU", "DP")}
        du = res["DU"]
        tail = {m: loss_values(m) > res[m]["x_star"] + 1e-6 for m in res}
        same = bool(np.array_equal(tail["DU"], tail["DP"]))  # same tail event {X > x*} (Prop. 7)
        fmt = lambda segs: "; ".join(f"[{lo:.4f},{hi:.4f}]" for lo, hi in segs)
        rows.append({
            "alphas": str(alphas), "x_star_DU": du["x_star"], "x_star_DP": res["DP"]["x_star"],
            "agent1_tail_event": is_tail_event(du["intervals"][0]),
            "agent1": fmt(du["intervals"][0]), "agent2": fmt(du["intervals"][1]), "agent3": fmt(du["intervals"][2]),
            "same_tail_event_DU_DP": same,
        })
        tag = "_".join(str(a) for a in alphas)
        plot_allocation(du["intervals"], du["x_star"], f"Example C.1, alphas={alphas}", f"figC4_alloc_{tag}")
    table = pd.DataFrame(rows)
    save_table(table, "figC4_exp2")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
