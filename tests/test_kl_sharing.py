import numpy as np
import pytest

from data.generate_synthetic import loss_values
from src.kl_sharing import choquet_es_sharing_kl, quantile_sharing_kl


def test_table2_saa_and_kl_first_row():
    du = loss_values("DU")
    saa = quantile_sharing_kl(du, (0.05, 0.1), 0.0)
    kl = quantile_sharing_kl(du, (0.05, 0.1), 0.02)
    assert (saa["initial"], saa["post"]) == (pytest.approx(0.925), pytest.approx(0.85))
    assert (kl["initial"], kl["post"]) == (pytest.approx(0.975), pytest.approx(0.95))
    assert kl["reduction"] < saa["reduction"]


def test_table2_dp_values():
    dp = loss_values("DP")
    out = quantile_sharing_kl(dp, (0.1, 0.1), 0.0)
    assert out["initial"] == pytest.approx(6.6667, abs=1e-4) and out["post"] == pytest.approx(4.0)


def test_post_sharing_risk_is_minus_infinity_for_large_pool():
    out = quantile_sharing_kl(loss_values("DU"), (0.2,) * 5, 0.0)
    assert out["post"] == float("-inf")


def test_sharing_reduces_risk_for_all_configurations():
    for model in ("DU", "DP"):
        v = loss_values(model)
        for alphas in [(0.05, 0.1), (0.3, 0.1), (0.1, 0.1, 0.05, 0.05, 0.05)]:
            for eps in (0.0, 0.02):
                out = quantile_sharing_kl(v, alphas, eps)
                assert out["post"] <= out["initial"] + 1e-12


def test_choquet_es_table_c4_saa_row():
    out = choquet_es_sharing_kl(loss_values("DU"), (0.05, 0.1), 0.0)
    assert out["initial"] == pytest.approx(0.9875) and out["post"] == pytest.approx(0.975)


def test_choquet_es_homogeneous_agents_have_zero_reduction():
    du = loss_values("DU")
    for eps in (0.0, 0.01, 0.02, 0.05):
        for n in (2, 5, 9):
            out = choquet_es_sharing_kl(du, (0.1,) * n, eps)
            assert out["reduction"] == pytest.approx(0.0, abs=1e-10)


def test_choquet_es_kl_more_conservative_than_saa():
    du = loss_values("DU")
    assert choquet_es_sharing_kl(du, (0.1, 0.1), 0.02)["post"] > choquet_es_sharing_kl(du, (0.1, 0.1), 0.0)["post"]
