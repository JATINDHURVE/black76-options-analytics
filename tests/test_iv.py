"""Implied volatility: round trips, edge cases and every 'no IV' case."""
import numpy as np
import pytest

from black76 import black76_price, implied_vol, iv_status, no_arbitrage_bounds, vega
from black76.iv import ABOVE_UPPER_BOUND, BAD_INPUT, NO_TIME_VALUE, OK, OUTSIDE_SIGMA_RANGE

F, R = 24_000.0, 0.065
STRIKES = np.arange(21_600.0, 26_401.0, 100.0)


@pytest.mark.parametrize("sigma", [0.06, 0.12, 0.25, 0.60, 1.50])
@pytest.mark.parametrize("days", [0.5, 3, 30, 120])
@pytest.mark.parametrize("right", ["C", "P"])
def test_round_trip(sigma, days, right):
    T = days / 365
    price = black76_price(F, STRIKES, T, R, sigma, right)
    iv = implied_vol(price, F, STRIKES, T, R, right)
    solved = np.isfinite(iv)
    # every option with a visible time value is solved ...
    lower, _ = no_arbitrage_bounds(F, STRIKES, T, R, right)
    assert np.all(solved[(price - lower) > 1e-6])
    # ... the price comes back exactly ...
    back = black76_price(F, STRIKES[solved], T, R, iv[solved], right)
    np.testing.assert_allclose(back, price[solved], rtol=1e-8, atol=1e-12)
    # ... and sigma comes back wherever the price actually depends on sigma
    sensitive = solved & (vega(F, STRIKES, T, R, sigma) > 1e-3)
    np.testing.assert_allclose(iv[sensitive], sigma, atol=1e-6)


def test_vectorised_matches_scalar():
    T = 5 / 365
    sig = np.linspace(0.08, 0.5, STRIKES.size)
    rights = np.where(STRIKES < F, "P", "C")
    price = black76_price(F, STRIKES, T, R, sig, rights)
    chain_iv = implied_vol(price, F, STRIKES, T, R, rights)
    one_by_one = [float(implied_vol(p, F, k, T, R, rt)) for p, k, rt in zip(price, STRIKES, rights)]
    np.testing.assert_allclose(chain_iv, one_by_one, rtol=1e-12)


def test_deep_otm_and_itm_round_trip():
    T = 10 / 365
    K = np.array([18_000.0, 30_000.0])          # deep OTM put, deep OTM call
    price = black76_price(F, K, T, R, 0.45, ["P", "C"])
    np.testing.assert_allclose(implied_vol(price, F, K, T, R, ["P", "C"]), 0.45, atol=1e-6)
    # deep ITM: price is almost all intrinsic, but a visible time value still solves
    itm = black76_price(F, 22_000.0, T, R, 0.45, "C")
    assert float(implied_vol(itm, F, 22_000.0, T, R, "C")) == pytest.approx(0.45, abs=1e-5)


def test_near_expiry():
    T = 5 / 525_600                               # five minutes left
    for K in (23_950.0, 24_000.0, 24_050.0):
        price = black76_price(F, K, T, R, 0.20, "C")
        assert float(implied_vol(price, F, K, T, R, "C")) == pytest.approx(0.20, abs=1e-6)


def test_zero_time_value_is_nan_and_flagged():
    T = 7 / 365
    intrinsic = np.exp(-R * T) * (F - 23_000.0)
    assert np.isnan(implied_vol(intrinsic, F, 23_000.0, T, R, "C"))
    assert iv_status(intrinsic, F, 23_000.0, T, R, "C") == NO_TIME_VALUE


def test_negative_time_value_is_nan_and_flagged():
    T = 7 / 365
    below = np.exp(-R * T) * (24_500.0 - F) - 5.0  # put trading 5 points under intrinsic
    assert np.isnan(implied_vol(below, F, 24_500.0, T, R, "P"))
    assert iv_status(below, F, 24_500.0, T, R, "P") == NO_TIME_VALUE


def test_above_upper_bound():
    T = 7 / 365
    too_high = np.exp(-R * T) * F + 1.0
    assert np.isnan(implied_vol(too_high, F, 24_000.0, T, R, "C"))
    assert iv_status(too_high, F, 24_000.0, T, R, "C") == ABOVE_UPPER_BOUND


def test_sigma_outside_search_range():
    T = 30 / 365
    price_at_6 = black76_price(F, 24_000.0, T, R, 6.0, "C")   # sigma 600% is above the 500% cap
    assert iv_status(price_at_6, F, 24_000.0, T, R, "C") == OUTSIDE_SIGMA_RANGE
    assert np.isnan(implied_vol(price_at_6, F, 24_000.0, T, R, "C"))
    # widening the range makes it solvable
    assert float(implied_vol(price_at_6, F, 24_000.0, T, R, "C", sigma_max=8.0)) == pytest.approx(6.0, abs=1e-6)


@pytest.mark.parametrize("T, price", [(0.0, 50.0), (-1 / 365, 50.0), (7 / 365, np.nan), (7 / 365, 0.0), (7 / 365, -3.0)])
def test_bad_inputs(T, price):
    assert np.isnan(implied_vol(price, F, 24_000.0, T, R, "C"))
    assert iv_status(price, F, 24_000.0, T, R, "C") == BAD_INPUT


def test_status_ok_for_normal_option():
    price = black76_price(F, 24_200.0, 3 / 365, R, 0.14, "C")
    assert iv_status(price, F, 24_200.0, 3 / 365, R, "C") == OK


def test_shape_is_kept():
    price = black76_price(F, STRIKES.reshape(7, 7), 3 / 365, R, 0.2, "C")
    assert implied_vol(price, F, STRIKES.reshape(7, 7), 3 / 365, R, "C").shape == (7, 7)
