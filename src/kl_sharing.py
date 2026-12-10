"""Risk sharing under KL-divergence ambiguity: closed forms of Propositions 15 and 16 (Sec. 6.1)."""

import numpy as np

from src.quantiles import (
    choquet_integral,
    discrete_var,
    kl_effective_level,
    kl_sup_probability,
)


def uniform_probs(values: np.ndarray) -> np.ndarray:
    """Equal atom probabilities of the DU / DP laws under the reference measure P."""
    return np.full(len(values), 1.0 / len(values))


def _reduction(initial: float, post: float) -> float:
    return 1.0 - post / initial


def quantile_sharing_kl(values: np.ndarray, alphas: tuple[float, ...], eps: float) -> dict:
    """Worst-case VaR over KL balls P_phi(P, eps): effective levels, R_init, R_post (Proposition 15).

    beta_i = g^{-1}_{phi,eps}(alpha_i); R_init = sum_i VaR_{beta_i}^P(X/n);
    R_post = VaR^P_{sum_i beta_i}(X), equal to -inf if sum_i beta_i >= 1.
    """
    n = len(alphas)
    probs = uniform_probs(values)
    betas = [kl_effective_level(a, eps) for a in alphas]
    initial = float(sum(discrete_var(values / n, probs, b) for b in betas))
    total = float(sum(betas))
    post = discrete_var(values, probs, total) if total < 1 else float("-inf")
    return {"betas": betas, "initial": initial, "post": post, "reduction": _reduction(initial, post)}


def choquet_es_sharing_kl(values: np.ndarray, alphas: tuple[float, ...], eps: float) -> dict:
    """Choquet ES with KL sup-probability capacities w_i = g_{KL,eps} o P (Proposition 16).

    R_init = sum_i I_{(w_i/alpha_i) ^ 1}(X/n); R_post = I_{g o P}(X) with
    g(t) = min_i (g_{KL,eps}(t)/alpha_i) ^ 1.
    """
    n = len(alphas)
    probs = uniform_probs(values)
    cache: dict[float, float] = {}

    def g(t: float) -> float:
        if t not in cache:
            cache[t] = kl_sup_probability(t, eps)
        return cache[t]

    initial = float(
        sum(choquet_integral(values / n, probs, lambda t, a=a: min(g(t) / a, 1.0)) for a in alphas)
    )
    post = choquet_integral(values, probs, lambda t: min(min(g(t) / a for a in alphas), 1.0))
    return {"initial": initial, "post": post, "reduction": _reduction(initial, post)}
