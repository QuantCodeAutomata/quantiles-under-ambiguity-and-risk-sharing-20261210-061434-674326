"""Optimal risk sharing of worst-case quantiles over finite ambiguity sets via MILP (CBC through PuLP).

Atomless setting: big-M reformulation (C.1) of problem (22). Discrete setting: threshold search with
binary feasibility problems (C.2). Both follow Appendix C.1 / C.2.
"""

from collections.abc import Sequence

import numpy as np
import pulp

from src import config
from src.quantiles import discrete_var, worst_case_var


def _check_inputs(values: np.ndarray, prob_sets: np.ndarray, alphas: tuple[float, ...]) -> None:
    n, (n_agents, _, m) = len(alphas), prob_sets.shape
    if n_agents != n or values.shape != (m,):
        raise ValueError("prob_sets must have shape (n, N_i, m) and values shape (m,)")
    if not np.allclose(prob_sets.sum(axis=2), 1.0):
        raise ValueError("every probability vector must sum to one")
    if any(not 0 < a < 1 for a in alphas):
        raise ValueError("alphas must lie in (0, 1)")


def solve_atomless_milp(
    values: np.ndarray,
    prob_sets: np.ndarray,
    alphas: tuple[float, ...],
    cell_probs: np.ndarray | None = None,
    big_m: float = config.BIG_M,
) -> dict:
    """Solve problem (C.1): minimise x s.t. x >= x_j - M(1 - z_j), sum_i s_ij >= 1 - z_j,
    sum_j p~_kj s_ij <= alpha_i, s in [0, 1], z binary.

    prob_sets holds p~_{kj}^{(i)} = p_{kj}^{(i)} P(B_j), i.e. the Q_k^{(i)}-masses of the cells
    (shape (n, N_i, m)); cell_probs is unused except for validation of the reference measure.
    Returns x_star (R_post, -inf if every state can be covered), s (n, m), z (m,).
    """
    values = np.asarray(values, dtype=float)
    _check_inputs(values, prob_sets, alphas)
    n, _, m = prob_sets.shape
    if cell_probs is not None and not np.isclose(np.sum(cell_probs), 1.0):
        raise ValueError("cell_probs must sum to one")
    x_low, x_high = values.min(), values.max()
    if big_m < x_high - x_low:
        raise ValueError("big_m must be at least max_j x_j - x_low")

    prob = pulp.LpProblem("atomless_risk_sharing", pulp.LpMinimize)
    x = pulp.LpVariable("x", lowBound=x_low - 1.0, upBound=x_high)  # x < x_low <=> -inf
    s = [[pulp.LpVariable(f"s_{i}_{j}", 0, 1) for j in range(m)] for i in range(n)]
    z = [pulp.LpVariable(f"z_{j}", cat="Binary") for j in range(m)]
    prob += x
    for j in range(m):
        prob += x >= float(values[j]) - big_m * (1 - z[j])
        prob += pulp.lpSum(s[i][j] for i in range(n)) >= 1 - z[j]
    for i in range(n):
        for k in range(prob_sets.shape[1]):
            prob += pulp.lpSum(float(prob_sets[i, k, j]) * s[i][j] for j in range(m)) <= alphas[i]
    status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"MILP not solved to optimality: {pulp.LpStatus[status]}")
    x_star = float(x.value())
    s_val = np.array([[v.value() for v in row] for row in s], dtype=float)
    if x_star < x_low - 1e-6:
        x_star = float("-inf")
    return {"x_star": x_star, "s": s_val, "z": np.array([v.value() for v in z])}


def allocation_fractions(s: np.ndarray) -> np.ndarray:
    """Cumulative boundaries sum_{k<=i} s_j^k clipped to [0, 1], shape (n+1, m), row 0 = 0.

    Agent i (i < n) owns the part {U in [c_{i-1}, c_i]} of cell j; agent n owns the rest (Sec. 7.1).
    """
    n, m = s.shape
    cum = np.vstack([np.zeros(m), np.minimum(np.cumsum(s, axis=0), 1.0)])
    cum[n] = 1.0
    return cum


def allocation_intervals(s: np.ndarray, values: np.ndarray, x_star: float) -> list[list[tuple[float, float]]]:
    """Intervals in the state space [0, 1] assigned to each agent on the tail event {X > x*}.

    Cell j covers [(j-1)/m, j/m); inside it agent i gets the sub-interval [c_{i-1}, c_i] of the
    cell (the independent U of Sec. 7.1 realised as the within-cell coordinate). Adjacent
    intervals of one agent are merged.
    """
    n, m = s.shape
    cum = allocation_fractions(s)
    intervals: list[list[tuple[float, float]]] = [[] for _ in range(n)]
    for j in range(m):
        if not values[j] > x_star:
            continue
        for i in range(n):
            lo, hi = (j + cum[i, j]) / m, (j + cum[i + 1, j]) / m
            if hi - lo < 1e-9:
                continue
            if intervals[i] and abs(intervals[i][-1][1] - lo) < 1e-9:
                intervals[i][-1] = (intervals[i][-1][0], hi)
            else:
                intervals[i].append((lo, hi))
    return intervals


def allocation_risk(
    values: np.ndarray, prob_sets: np.ndarray, alphas: tuple[float, ...], s: np.ndarray, x_star: float
) -> tuple[float, np.ndarray]:
    """Total risk sum_i sup_Q VaR_{alpha_i}^Q(X_i*) of X_i* = (X - x*) 1_{A_i*} + x*/n (Sec. 7.1).

    The law of X_i* under Q_k^{(i)} is computed exactly from the fractions of each cell that A_i*
    occupies. Returns the total and the per-agent risks.
    """
    n, _, m = prob_sets.shape
    cum = allocation_fractions(s)
    fractions = np.diff(cum, axis=0)  # (n, m): share of cell j in A_i*
    per_agent = np.zeros(n)
    for i in range(n):
        in_a = values - x_star + x_star / n
        support = np.concatenate([in_a, [x_star / n]])
        per_agent[i] = max(
            _var_of_cell_law(support, prob_sets[i, k], fractions[i], alphas[i])
            for k in range(prob_sets.shape[1])
        )
    return float(per_agent.sum()), per_agent


def _var_of_cell_law(support: np.ndarray, cell_mass: np.ndarray, share: np.ndarray, alpha: float) -> float:
    """VaR_alpha of X_i* when A_i* takes the fraction `share` of each cell with mass `cell_mass`."""
    probs = np.concatenate([cell_mass * share, [1.0 - np.sum(cell_mass * share)]])
    return discrete_var(support, probs, alpha, tol=config.MILP_FEASIBILITY_TOL)


def _feasibility_solver(solver: str) -> pulp.LpSolver:
    """MILP solver of the discrete feasibility checks: CBC (paper) or HiGHS for large instances."""
    if solver == "cbc":
        return pulp.PULP_CBC_CMD(msg=0)
    if solver == "highs":
        return pulp.HiGHS(msg=False)
    raise ValueError("DISCRETE_SOLVER must be 'cbc' or 'highs'")


def _solve_feasibility(
    q: list[np.ndarray], alphas: tuple[float, ...], tail: np.ndarray, solver: str
) -> np.ndarray | None:
    """Binary feasibility: assign every tail state to one agent with sup_k sum_{tail} q_kr s_ir <= alpha_i.

    q[i] has shape (N_i, m) in loss-ascending order; tail is the index array of tail states
    (states below the threshold do not enter any constraint). Returns the (n, m) 0/1 assignment
    (zero outside the tail) or None when infeasible.
    """
    n, m = len(q), q[0].shape[1]
    out = np.zeros((n, m), dtype=int)
    load = [np.zeros(q[i].shape[0]) for i in range(n)]
    free_state = []
    for j in tail:
        negligible = [i for i in range(n) if q[i][:, j].max() <= config.NEGLIGIBLE_PROB]
        if negligible:
            # A state that is numerically null for some agent is given to that agent without a binary variable.
            out[negligible[0], j] = 1
            load[negligible[0]] += q[negligible[0]][:, j]
        else:
            free_state.append(j)
    rhs = [alphas[i] + config.ATOL - load[i] for i in range(n)]
    if any((r < 0).any() for r in rhs):
        return None
    prob = pulp.LpProblem("discrete_feasibility", pulp.LpMinimize)
    s = [{j: pulp.LpVariable(f"s_{i}_{j}", cat="Binary") for j in free_state} for i in range(n)]
    prob += 0
    for j in free_state:
        prob += pulp.lpSum(s[i][j] for i in range(n)) == 1
    for i in range(n):
        for k in range(q[i].shape[0]):
            prob += pulp.lpSum(float(q[i][k, j]) * s[i][j] for j in free_state) <= float(rhs[i][k])
    status = pulp.LpStatus[prob.solve(_feasibility_solver(solver))]
    if status == "Infeasible":
        return None
    if status != "Optimal":
        raise RuntimeError(f"feasibility MILP failed: {status}")
    for i in range(n):
        for j in free_state:
            out[i, j] = round(s[i][j].value())
    return out


def solve_discrete_sharing(
    values: np.ndarray, prob_sets: Sequence[np.ndarray], alphas: tuple[float, ...], search: str = "enumerate",
    solver: str = config.DISCRETE_SOLVER,
) -> dict:
    """Optimal risk sharing on a finite state space, problem (C.2): states cannot be split.

    States are sorted by loss; for threshold index l (1-based) the tail is {l, ..., m} and
    x = X(omega_{j_{l-1}}) (-inf for l = 1). Feasibility is monotone in l, so the first feasible l*
    gives x*. search="enumerate" tries l = 1, 2, ... as in Appendix C.2; "binary" bisects on l (same result by monotonicity).
    `solver` is 'cbc' or 'highs'.
    Returns x_star, l_star, owner (m,) agent index of each state (original order, below-threshold
    states go to the last agent) and tail_mask.
    """
    values = np.asarray(values, dtype=float)
    n, m = len(alphas), len(values)
    if len(prob_sets) != n or any(np.shape(p)[1] != m or not np.allclose(np.sum(p, axis=1), 1.0) for p in prob_sets):
        raise ValueError("prob_sets must hold one (N_i, m) array of probability vectors per agent")
    order = np.argsort(values, kind="stable")
    q = [np.asarray(p)[:, order] for p in prob_sets]
    cache: dict[int, np.ndarray | None] = {}

    def feasible(l: int) -> bool:
        if l not in cache:
            cache[l] = _solve_feasibility(q, alphas, np.arange(l - 1, m), solver)
        return cache[l] is not None

    if search == "enumerate":
        l_star = next(l for l in range(1, m + 2) if feasible(l))
    elif search == "binary":
        lo, hi = 1, m + 1  # l = m + 1 (empty tail) is always feasible
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if feasible(mid) else (mid + 1, hi)
        l_star = lo
    else:
        raise ValueError("search must be 'binary' or 'enumerate'")

    assignment = cache[l_star]
    x_star = float("-inf") if l_star == 1 else float(values[order[l_star - 2]])
    owner = np.full(m, n - 1)
    tail_mask = np.zeros(m, dtype=bool)
    for pos, state in enumerate(order):
        if pos >= l_star - 1:
            owner[state] = int(np.argmax(assignment[:, pos]))
            tail_mask[state] = True
    return {"x_star": x_star, "l_star": l_star, "owner": owner, "tail_mask": tail_mask}


def discrete_allocation_risk(
    values: np.ndarray, prob_sets: Sequence[np.ndarray], alphas: tuple[float, ...], owner: np.ndarray, x_star: float
) -> float:
    """sum_i sup_Q VaR_{alpha_i}^Q(X_i*) for X_i* = (X - x*) 1_{A_i*} + x*/n, A_i* = owner == i."""
    n = len(alphas)
    total = 0.0
    for i in range(n):
        x_i = (values - x_star) * (owner == i) + x_star / n
        total += worst_case_var(x_i, prob_sets[i], alphas[i])
    return float(total)
