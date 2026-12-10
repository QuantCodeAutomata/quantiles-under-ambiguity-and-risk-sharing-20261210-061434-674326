"""Worst-case VaR and Choquet ES over KL, Wasserstein and moment ambiguity sets (Sec. 7.3, Appendix C.4).

The reference measure is the empirical law of N samples of the loss X(x) = max_j {a_j^T x + b_j}.
"""

import numpy as np

from src.quantiles import binary_kl, discrete_var, kl_sup_probability


def loss_at(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
    """X(x_i) = max_j {a_j^T x_i + b_j} for samples x of shape (N, d); returns shape (N,)."""
    return (x @ a.T + b).max(axis=1)


def distances_to_upper_set(a: np.ndarray, b: np.ndarray, x: np.ndarray, level: float) -> np.ndarray:
    """z_i(level) = d(x_i, {X >= level}) = min_j max(0, (level - b_j - a_j^T x_i)/||a_j||_2) (Prop. 17).

    {X >= level} is the union of the closed half-spaces {a_j^T x + b_j >= level}.
    """
    norms = np.linalg.norm(a, axis=1)
    gaps = (level - b - x @ a.T) / norms
    return np.maximum(gaps, 0.0).min(axis=1)


def _wasserstein_cost(z: np.ndarray, alpha: float) -> float:
    """sum_{i<=floor(N alpha)} z_(i)^2 + (N alpha - floor(N alpha)) z_(floor(N alpha)+1)^2 (Prop. 17, p = 2)."""
    n_alpha = len(z) * alpha
    k = int(np.floor(n_alpha + 1e-9))
    sq = np.sort(z) ** 2
    cost = float(sq[:k].sum())
    frac = n_alpha - k
    if frac > 1e-9 and k < len(sq):
        cost += frac * sq[k]
    return cost


def empirical_var(values: np.ndarray, alpha: float) -> float:
    """SAA VaR_alpha of the empirical law: inf{x : #{X_i >= x}/N <= alpha}."""
    return discrete_var(values, np.full(len(values), 1.0 / len(values)), alpha)


def wasserstein_worst_var(
    a: np.ndarray, b: np.ndarray, x: np.ndarray, alpha: float, eps: float, tol: float = 1e-10
) -> float:
    """sup VaR over the 2-Wasserstein ball B_2(P_N, eps): inf{l : cost(l) >= N eps^2} (Proposition 17).

    cost(l) is non-decreasing in l, so the infimum is found by bisection; eps = 0 gives the SAA VaR.
    """
    values = loss_at(a, b, x)
    if eps == 0:
        return empirical_var(values, alpha)
    n = len(values)
    target = n * eps**2
    low = float(values.min())
    high = float(values.max()) + 10.0 * eps + 1.0
    while _wasserstein_cost(distances_to_upper_set(a, b, x, high), alpha) < target:
        high += 2 * (high - low)
    while high - low > tol * max(1.0, abs(high)):
        mid = 0.5 * (low + high)
        if _wasserstein_cost(distances_to_upper_set(a, b, x, mid), alpha) >= target:
            high = mid
        else:
            low = mid
    return float(high)


def kl_worst_var(values: np.ndarray, alpha: float, eps: float) -> float:
    """sup VaR over the KL ball: inf{l : g_{KL,eps}(P_N(X >= l)) <= alpha}, attained at a sample value.

    P_N(X >= l) <= M/N  iff  l > v_(N-M), hence the infimum equals v_(N-M*) with
    M* the largest count with g_{KL,eps}(M/N) <= alpha (g is non-decreasing).
    """
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    counts = [m for m in range(n + 1) if kl_sup_probability(m / n, eps) <= alpha + 1e-12]
    m_star = max(counts)
    return float(v[n - m_star - 1] if m_star < n else -np.inf) if m_star > 0 else float(v[-1])


def moment_worst_var(values: np.ndarray, alpha: float) -> float:
    """sup VaR over {Q : E^Q X = mu, Var^Q X = sigma^2} = mu + sigma sqrt((1-alpha)/alpha) (Appendix B.3)."""
    return float(values.mean() + values.std() * np.sqrt((1 - alpha) / alpha))


def _choquet_from_capacity(values: np.ndarray, capacity: np.ndarray, alpha: float) -> float:
    """ES_alpha^w = I_{(w/alpha) ^ 1}(X) with capacity[k-1] = w({X >= v_(k)}) for descending v_(k).

    Choquet integral of the sorted losses v_(1) >= ... >= v_(N): sum_k (v_(k) - v_(k+1)) w~(A_k), with
    v_(N+1) := 0 for non-negative parts handled through translation by the smallest loss.
    """
    v = np.sort(values)[::-1]
    shift = v[-1]
    w = np.minimum(capacity / alpha, 1.0)
    steps = v - np.r_[v[1:], shift]
    return float(shift + np.sum(steps * w))


def _descending_levels(values: np.ndarray) -> np.ndarray:
    return np.sort(values)[::-1]


def kl_choquet_es(values: np.ndarray, alpha: float, eps: float) -> float:
    """Choquet ES with w = g_{KL,eps} o P_N (Sec. 5.1, 6.1)."""
    n = len(values)
    cap = np.array([kl_sup_probability(k / n, eps) for k in range(1, n + 1)])
    return _choquet_from_capacity(values, cap, alpha)


def wasserstein_choquet_es(
    a: np.ndarray, b: np.ndarray, x: np.ndarray, alpha: float, eps: float
) -> float:
    """Choquet ES with the sup-probability capacity of the 2-Wasserstein ball (Appendix C.4).

    w({X >= l}) = (1/N)[#{X_i >= l} + fractional knapsack gain], filling the smallest costs
    z_i(l)^2 first under the budget N eps^2 (each unit of mass of x_i moved to the set costs z_i^2).
    """
    values = loss_at(a, b, x)
    n = len(values)
    levels = _descending_levels(values)
    cap = np.empty(n)
    for idx, level in enumerate(levels):
        z = distances_to_upper_set(a, b, x, level)
        inside = int(np.sum(values >= level))
        costs = np.sort(z[values < level] ** 2)
        budget, gain = n * eps**2, 0.0
        for c in costs:
            if c <= 0:
                gain += 1.0
            elif budget >= c:
                gain += 1.0
                budget -= c
            else:
                gain += budget / c
                break
        cap[idx] = min((inside + gain) / n, 1.0)
    return _choquet_from_capacity(values, cap, alpha)


def moment_choquet_es(values: np.ndarray, alpha: float) -> float:
    """Choquet ES for the moment set: mu + sigma (1/alpha) int_0^alpha sqrt((1-t)/t) dt (closed form).

    int_0^alpha sqrt((1-t)/t) dt = arcsin(sqrt(alpha)) + sqrt(alpha (1-alpha)).
    """
    integral = np.arcsin(np.sqrt(alpha)) + np.sqrt(alpha * (1 - alpha))
    return float(values.mean() + values.std() * integral / alpha)
