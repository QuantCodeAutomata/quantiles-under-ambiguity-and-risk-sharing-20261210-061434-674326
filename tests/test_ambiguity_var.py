import numpy as np
import pytest

from src.ambiguity_var import (distances_to_upper_set, empirical_var, kl_worst_var, loss_at, moment_worst_var,
                               wasserstein_worst_var)


@pytest.fixture()
def sample():
    rng = np.random.RandomState(3)
    a, b = rng.normal(size=(6, 5)), rng.normal(size=6)
    x = rng.normal(size=(200, 5))
    return a, b, x, loss_at(a, b, x)


def test_loss_is_max_of_affine_pieces(sample):
    a, b, x, v = sample
    assert v[0] == pytest.approx(max(a[j] @ x[0] + b[j] for j in range(6)))


def test_distance_is_zero_inside_upper_set(sample):
    a, b, x, v = sample
    assert np.allclose(distances_to_upper_set(a, b, x, v.min() - 1.0), 0.0)
    assert (distances_to_upper_set(a, b, x, v.max() + 1.0) > 0).all()


def test_eps_zero_all_equal_empirical(sample):
    a, b, x, v = sample
    saa = empirical_var(v, 0.1)
    assert kl_worst_var(v, 0.1, 0.0) == pytest.approx(saa)
    assert wasserstein_worst_var(a, b, x, 0.1, 0.0) == pytest.approx(saa)


def test_worst_case_vars_nondecreasing_in_eps(sample):
    a, b, x, v = sample
    kl = [kl_worst_var(v, 0.1, e) for e in (0.0, 0.1, 0.2, 0.5, 1.0)]
    wd = [wasserstein_worst_var(a, b, x, 0.1, e) for e in (0.0, 0.2, 0.4, 0.8)]
    assert all(p <= q + 1e-12 for p, q in zip(kl, kl[1:]))
    assert all(p <= q + 1e-9 for p, q in zip(wd, wd[1:]))
    assert kl[-1] <= v.max() + 1e-12


def test_kl_levels_off_at_sample_maximum(sample):
    _, _, _, v = sample
    assert kl_worst_var(v, 0.1, 10.0) == pytest.approx(v.max())


def test_wasserstein_grows_roughly_linearly(sample):
    a, b, x, _ = sample
    w = [wasserstein_worst_var(a, b, x, 0.1, e) for e in (0.5, 1.0, 1.5)]
    assert w[1] - w[0] == pytest.approx(w[2] - w[1], rel=0.2)


def test_moment_bound_formula(sample):
    _, _, _, v = sample
    assert moment_worst_var(v, 0.1) == pytest.approx(v.mean() + 3 * v.std())
    assert moment_worst_var(v, 0.1) >= empirical_var(v, 0.1)


def test_wasserstein_es_equals_empirical_at_zero_and_exceeds_sample_maximum(sample):
    from src.ambiguity_var import kl_choquet_es, wasserstein_choquet_es

    a, b, x, v = sample
    assert wasserstein_choquet_es(a, b, x, 0.1, 0.0) == pytest.approx(kl_choquet_es(v, 0.1, 0.0))
    es = [wasserstein_choquet_es(a, b, x, 0.1, e) for e in (0.1, 0.4, 1.0)]
    assert es[0] < es[1] < es[2]
    assert es[2] > v.max()


def test_wasserstein_capacity_is_zero_budget_empirical_probability(sample):
    from src.ambiguity_var import _wasserstein_capacity

    a, b, x, v = sample
    level = np.quantile(v, 0.9)
    assert _wasserstein_capacity(a, b, x, v, level, 0.0) == pytest.approx(np.mean(v >= level))
