import numpy as np
import pytest

from src.quantiles import (binary_kl, choquet_es, choquet_integral, discrete_var, kl_effective_level,
                           kl_sup_probability, worst_case_var)

DU = np.arange(1, 21) / 20
UNIF = np.full(20, 0.05)


def test_var_discrete_uniform_matches_paper_values():
    assert discrete_var(DU, UNIF, 0.05) == pytest.approx(0.95)
    assert discrete_var(DU, UNIF, 0.1) == pytest.approx(0.90)


def test_var_is_minus_infinity_when_alpha_at_least_one():
    assert discrete_var(DU, UNIF, 1.0) == float("-inf")


def test_var_decreasing_in_alpha():
    v = [discrete_var(DU, UNIF, a) for a in (0.05, 0.1, 0.3, 0.5)]
    assert all(x >= y for x, y in zip(v, v[1:]))


def test_var_positively_homogeneous_and_translation_invariant():
    assert discrete_var(3 * DU, UNIF, 0.1) == pytest.approx(3 * discrete_var(DU, UNIF, 0.1))
    assert discrete_var(DU + 2, UNIF, 0.1) == pytest.approx(discrete_var(DU, UNIF, 0.1) + 2)


def test_var_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        discrete_var(DU, UNIF[:5], 0.1)


def test_worst_case_var_is_max_over_set():
    skew = np.r_[np.full(19, 0.01), 0.81]
    wc = worst_case_var(DU, np.vstack([UNIF, skew]), 0.1)
    assert wc == max(discrete_var(DU, UNIF, 0.1), discrete_var(DU, skew, 0.1))


def test_kl_effective_level_example_from_paper():
    assert kl_effective_level(0.05, 0.02) == pytest.approx(0.0178, abs=1e-4)
    assert kl_effective_level(0.1, 0.0) == pytest.approx(0.1)
    beta = kl_effective_level(0.1, 0.02)
    assert 0 < beta < 0.1
    assert binary_kl(0.1, beta) == pytest.approx(0.02, abs=1e-8)


def test_kl_sup_probability_properties():
    assert kl_sup_probability(0.0, 0.02) == 0.0
    assert kl_sup_probability(1.0, 0.02) == 1.0
    assert kl_sup_probability(0.3, 0.0) == pytest.approx(0.3)
    assert kl_sup_probability(np.exp(-0.05), 0.0500001) == pytest.approx(1.0)
    assert kl_sup_probability(0.9, 0.05) < 1.0
    assert kl_sup_probability(0.3, 0.02) > 0.3


def test_choquet_es_du_matches_paper_value():
    es = choquet_es(DU, UNIF, 0.1, lambda t: t)
    assert es == pytest.approx(0.975)


def test_choquet_integral_translation_invariance_for_negative_values():
    g = lambda t: min(t / 0.1, 1.0)
    assert choquet_integral(DU - 2, UNIF, g) == pytest.approx(choquet_integral(DU, UNIF, g) - 2)
