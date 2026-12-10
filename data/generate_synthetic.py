"""Synthetic inputs of the experiments: loss models, ambiguity-set densities, piecewise-linear losses."""

import numpy as np

from src import config


def loss_values(model: str, m: int = config.CELLS_M) -> np.ndarray:
    """Loss X on cells B_j (or atoms omega_j), j = 1..m (Sec. 7.1, Table 1 notes).

    DU: X = j/m (uniform on {j/m}). DP: X is distributed as 1/Y with Y uniform on {j/m}; cells are
    labelled in increasing order of loss, so that DU and DP are increasing transforms of the same
    ordered state variable (Appendix C.1, Prop. 7): X = m/(m - j + 1).
    """
    j = np.arange(1, m + 1, dtype=float)
    if model == "DU":
        return j / m
    if model == "DP":
        return m / (m + 1.0 - j)
    raise ValueError(f"unknown loss model {model!r}")


def paper_simplex_vectors(n_agents: int = 5) -> np.ndarray:
    """Vectors p~_{kj}^{(i)} of Example 3 / Figure C.1, shape (n_agents, 3, m).

    Uniform on the m-simplex with RandomState(42), drawn agent by agent and measure by measure
    (Appendix C.1, "Details related to Example 3"); this order reproduces the values of Figure C.1.
    """
    rng = np.random.RandomState(config.SEED)
    draws = rng.dirichlet(np.ones(config.CELLS_M), size=5 * config.N_MEASURES_PER_AGENT)
    return draws.reshape(5, config.N_MEASURES_PER_AGENT, config.CELLS_M)[:n_agents]


def random_simplex_vectors(
    n_agents: int,
    rng: np.random.RandomState,
    n_measures: int = config.N_MEASURES_PER_AGENT,
    m: int = config.CELLS_M,
) -> np.ndarray:
    """Vectors p~ uniform on the m-simplex (Dirichlet(1,...,1)), shape (n_agents, n_measures, m)."""
    return rng.dirichlet(np.ones(m), size=(n_agents, n_measures))


def sort_for_monotone_likelihood_ratio(vectors: np.ndarray) -> np.ndarray:
    """Example C.1: agent 1 descending in j, all other agents ascending in j."""
    out = np.sort(vectors, axis=2)
    out[0] = out[0][:, ::-1]
    return out


def piecewise_linear_loss(
    rng: np.random.RandomState,
    dim: int = config.EXP5_DIM,
    n_pieces: int = config.EXP5_N_PIECES,
) -> tuple[np.ndarray, np.ndarray]:
    """Random coefficients a_j in R^dim, b_j in R of X(x) = max_j {a_j^T x + b_j} (Sec. 7.3)."""
    return rng.normal(size=(n_pieces, dim)), rng.normal(size=n_pieces)


def gaussian_samples(rng: np.random.RandomState, n: int, dim: int = config.EXP5_DIM) -> np.ndarray:
    """N iid samples x_i ~ N(0, I_dim) (Sec. 7.3)."""
    return rng.normal(size=(n, dim))
