import numpy as np
import pytest

from data.generate_synthetic import loss_values, paper_simplex_vectors, random_simplex_vectors, sort_for_monotone_likelihood_ratio
from src.milp_sharing import (allocation_intervals, allocation_risk, discrete_allocation_risk, solve_atomless_milp,
                              solve_discrete_sharing)
from src.quantiles import initial_risk


def _sets(n):
    return paper_simplex_vectors(5)[:n]


def test_simplex_vectors_are_probability_vectors():
    p = paper_simplex_vectors(5)
    assert p.shape == (5, 3, 20)
    assert np.allclose(p.sum(axis=2), 1.0) and (p >= 0).all()


def test_loss_models_increasing_with_expected_range():
    du, dp = loss_values("DU"), loss_values("DP")
    assert du[-1] == 1.0 and dp[0] == 1.0 and dp[-1] == 20.0
    assert (np.diff(du) > 0).all() and (np.diff(dp) > 0).all()


@pytest.mark.parametrize("alphas,x_du", [((0.05, 0.1), 0.85), ((0.1, 0.1), 0.80), ((0.3, 0.1), 0.70)])
def test_table1_post_sharing_values_n2(alphas, x_du):
    values = loss_values("DU")
    sol = solve_atomless_milp(values, _sets(2), alphas)
    assert sol["x_star"] == pytest.approx(x_du, abs=1e-6)


def test_allocation_is_feasible_and_optimal():
    values = loss_values("DU")
    alphas = (0.1, 0.1, 0.05, 0.05, 0.05)
    sets = _sets(5)
    sol = solve_atomless_milp(values, sets, alphas)
    total, _ = allocation_risk(values, sets, alphas, sol["s"], sol["x_star"])
    assert total == pytest.approx(sol["x_star"], abs=1e-6)
    tail = values > sol["x_star"] + 1e-9
    assert (sol["s"].sum(axis=0)[tail] >= 1 - 1e-6).all()


def test_sharing_never_increases_risk():
    rng = np.random.RandomState(1)
    values = loss_values("DP")
    for alphas in [(0.05, 0.1), (0.3, 0.1)]:
        sets = random_simplex_vectors(2, rng)
        sol = solve_atomless_milp(values, sets, alphas)
        assert sol["x_star"] <= initial_risk(values, sets, alphas) + 1e-9


def test_du_and_dp_share_the_same_composition():
    alphas = (0.1, 0.1, 0.05)
    sets = sort_for_monotone_likelihood_ratio(paper_simplex_vectors(3))
    du, dp = loss_values("DU"), loss_values("DP")
    x_du = solve_atomless_milp(du, sets, alphas)["x_star"]
    x_dp = solve_atomless_milp(dp, sets, alphas)["x_star"]
    assert np.array_equal(du > x_du + 1e-6, dp > x_dp + 1e-6)


def test_mlr_agent1_region_is_tail_event():
    values = loss_values("DU")
    sets = sort_for_monotone_likelihood_ratio(paper_simplex_vectors(3))
    sol = solve_atomless_milp(values, sets, (0.1, 0.1, 0.05))
    iv = allocation_intervals(sol["s"][[1, 2, 0]], values, sol["x_star"])
    assert len(iv[2]) == 1 and iv[2][0][1] == pytest.approx(1.0)


@pytest.mark.parametrize("alphas,x_star", [((0.1, 0.1), 0.80), ((0.3, 0.1), 0.70)])
def test_discrete_sharing_table_c2(alphas, x_star):
    values = loss_values("DU")
    sets = [p for p in paper_simplex_vectors(2)]
    sol = solve_discrete_sharing(values, sets, alphas)
    assert sol["x_star"] == pytest.approx(x_star)
    assert discrete_allocation_risk(values, sets, alphas, sol["owner"], sol["x_star"]) == pytest.approx(x_star, abs=1e-6)


def test_discrete_search_modes_agree_and_not_below_atomless():
    values = loss_values("DU")
    alphas = (0.1, 0.1)
    sets = [p for p in paper_simplex_vectors(2)]
    a = solve_discrete_sharing(values, sets, alphas, search="enumerate")
    b = solve_discrete_sharing(values, sets, alphas, search="binary")
    assert a["x_star"] == b["x_star"]
    atomless = solve_atomless_milp(values, np.array(sets), alphas)["x_star"]
    assert a["x_star"] >= atomless - 1e-9


def test_discrete_rejects_bad_probabilities():
    with pytest.raises(ValueError):
        solve_discrete_sharing(loss_values("DU"), [np.ones((3, 20)), np.ones((3, 20))], (0.1, 0.1))
