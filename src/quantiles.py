"""Quantiles, KL-divergence tail levels and Choquet integrals on discrete distributions."""

import numpy as np
from scipy.optimize import brentq

from src import config


def binary_kl(t: float, x: float) -> float:
    """KL divergence d(t || x) = t log(t/x) + (1-t) log((1-t)/(1-x)) of two Bernoulli laws.

    Equals x*phi(t/x) + (1-x)*phi((1-t)/(1-x)) for phi(u) = u log u - u + 1 (Sec. 6.1).
    """
    value = 0.0
    if t > 0:
        value += t * np.log(t / x)
    if t < 1:
        value += (1 - t) * np.log((1 - t) / (1 - x))
    return float(value)


def discrete_var(values: np.ndarray, probs: np.ndarray, alpha: float, tol: float = config.ATOL) -> float:
    """VaR_alpha^Q(Z) = inf{x : Q(Z >= x) <= alpha} for a discrete Z (Sec. 3, Table 1 notes).

    Returns -inf when alpha >= 1 (the whole mass is allowed in the tail).
    """
    values, probs = np.asarray(values, dtype=float), np.asarray(probs, dtype=float)
    if values.shape != probs.shape or values.ndim != 1:
        raise ValueError("values and probs must be one-dimensional arrays of equal length")
    order = np.argsort(values, kind="stable")
    z, q = values[order], probs[order]
    tail = np.cumsum(q[::-1])[::-1]  # tail[l] = Q(Z >= z_l) (ties handled below)
    uniq_start = np.r_[True, z[1:] > z[:-1]]
    for l in np.flatnonzero(uniq_start):
        if tail[l] <= alpha + tol:
            return float("-inf") if l == 0 else float(z[l - 1])
    return float(z[-1])  # alpha < 0 only; the infimum is then the largest atom


def worst_case_var(values: np.ndarray, prob_set: np.ndarray, alpha: float) -> float:
    """sup_{Q in P} VaR_alpha^Q(Z) for a finite set P (rows of prob_set), Sec. 7.1."""
    return max(discrete_var(values, q, alpha) for q in np.atleast_2d(prob_set))


def initial_risk(values: np.ndarray, prob_sets: np.ndarray, alphas: tuple[float, ...]) -> float:
    """R_init = sum_i sup_{Q in P_i} VaR_{alpha_i}^Q(X/n), prob_sets has shape (n, N_i, m)."""
    n = len(alphas)
    if len(prob_sets) != n:
        raise ValueError("need one ambiguity set per agent")
    return float(sum(worst_case_var(values / n, prob_sets[i], alphas[i]) for i in range(n)))


def kl_effective_level(alpha: float, eps: float) -> float:
    """beta = g_{phi,eps}^{-1}(alpha): root in (0, alpha] of d(alpha || beta) = eps (Sec. 6.1, Prop. 15)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    if eps < 0:
        raise ValueError("eps must be non-negative")
    if eps == 0:
        return float(alpha)
    low = config.BETA_BRACKET_LOW
    if binary_kl(alpha, low) < eps:
        raise ValueError("no root: eps too large for this alpha")
    return float(brentq(lambda b: binary_kl(alpha, b) - eps, low, alpha, xtol=1e-15, rtol=1e-14))


def kl_sup_probability(x: float, eps: float) -> float:
    """g_{KL,eps}(x) = sup{Q(A) : D_KL(Q||P) <= eps} for P(A) = x (Sec. 6.1, Lemma A.1).

    g(0) = 0, g(1) = 1, g(x) = 1 when log(1/x) <= eps, else the root t in [x, 1) of d(t || x) = eps.
    """
    if not 0 <= x <= 1:
        raise ValueError("x must lie in [0, 1]")
    if x <= 0:
        return 0.0
    if x >= 1 or eps <= 0:
        return float(x)
    if np.log(1 / x) <= eps:
        return 1.0
    return float(brentq(lambda t: binary_kl(t, x) - eps, x, 1 - 1e-16, xtol=1e-15, rtol=1e-14))


def kl_sup_probability_array(x: np.ndarray, eps: float) -> np.ndarray:
    """Vectorised g_{KL,eps} over an array of probabilities."""
    return np.array([kl_sup_probability(float(v), eps) for v in np.ravel(x)]).reshape(np.shape(x))


def choquet_integral(values: np.ndarray, probs: np.ndarray, distortion) -> float:
    """Choquet integral I_{g o P}(Z) of a discrete Z with respect to the capacity g o P.

    Sorted ascending z_(1) <= ... <= z_(m): I = sum_k z_(k) [g(P(Z >= z_(k))) - g(P(Z >= z_(k+1)))]
    (distortion form of Sec. 5.1); valid for negative values since g(1) = 1.
    """
    values, probs = np.asarray(values, dtype=float), np.asarray(probs, dtype=float)
    order = np.argsort(values, kind="stable")
    z, q = values[order], probs[order]
    tail = np.cumsum(q[::-1])[::-1]
    tail = np.minimum(tail, 1.0)
    g_tail = np.array([distortion(float(t)) for t in tail])
    weights = g_tail - np.r_[g_tail[1:], 0.0]
    return float(np.sum(z * weights))


def choquet_es(values: np.ndarray, probs: np.ndarray, alpha: float, capacity_g) -> float:
    """ES_alpha^w(Z) = I_{(w/alpha) ^ 1}(Z) with w = g o P (Proposition 9)."""
    return choquet_integral(values, probs, lambda t: min(capacity_g(t) / alpha, 1.0))
