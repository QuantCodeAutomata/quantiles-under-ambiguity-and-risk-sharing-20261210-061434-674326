import numpy as np
import pandas as pd
import pytest

from data.data_loader import load_ohlcv
from src import config
from src.milp_sharing import solve_discrete_sharing
from src.quantiles import initial_risk
from src.sp500_sharing import (build_ambiguity_sets, empirical_on_grid, fitted_on_grid, log_losses, make_grid,
                               randomized_losses, total_loss)


def _synthetic_losses(years: int = 10) -> pd.Series:
    idx = pd.bdate_range("2014-01-01", periods=252 * years)
    idx = idx[idx.year <= 2013 + years]
    rng = np.random.RandomState(0)
    return pd.Series(rng.standard_t(4, len(idx)) * 0.008, index=idx)


def test_log_loss_and_total_loss_identity():
    close = pd.Series([100.0, 99.0, 101.0])
    L = log_losses(close)
    assert len(L) == 2
    assert total_loss(L.values) == pytest.approx(1 - close.values[1:] / close.values[:-1])


def test_log_losses_rejects_nonpositive_prices():
    with pytest.raises(ValueError):
        log_losses(pd.Series([1.0, 0.0]))


def test_grid_has_700_points():
    g = make_grid()
    assert len(g) == config.SP_GRID_POINTS and g[0] == -0.15 and g[-1] == 0.15


def test_grid_distributions_are_probability_vectors():
    g = make_grid()
    s = _synthetic_losses().values
    assert empirical_on_grid(s, g).sum() == pytest.approx(1.0)
    for fam in ("normal", "t"):
        assert fitted_on_grid(s[:252], g, fam).sum() == pytest.approx(1.0)


def test_ambiguity_set_sizes_match_section_8():
    sets = build_ambiguity_sets(_synthetic_losses(), make_grid())
    assert [len(s) for s in sets] == [2, 5, 10, 20]


def test_randomization_is_atomless_and_small():
    s = np.zeros(100)
    r = randomized_losses(s)
    assert len(np.unique(r)) == 100 and np.abs(r).max() <= config.SP_RANDOMIZATION_WIDTH


def test_sharing_on_grid_reduces_risk():
    g = make_grid()
    sets = build_ambiguity_sets(_synthetic_losses(), g)
    values = total_loss(g)
    alphas = (0.05,) * 4
    sol = solve_discrete_sharing(values, sets, alphas, search="binary", solver=config.SP_SOLVER)
    init = sum(initial_risk(values / 4, s[None], (a,)) for s, a in zip(sets, alphas))
    assert sol["x_star"] < init


@pytest.mark.market_data
def test_loaded_slice_gives_plausible_daily_losses(spy_slice):
    L = log_losses(spy_slice)
    assert 400 < len(L) < 600
    assert abs(L.mean()) < 0.01 and 0.003 < L.std() < 0.05
    assert L.index.is_monotonic_increasing
