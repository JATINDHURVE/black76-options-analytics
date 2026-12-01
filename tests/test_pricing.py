"""Black-76 price formula: parity, bounds, a closed-form ATM value, input handling."""
import numpy as np
import pytest
from scipy.stats import norm

from black76 import black76_price, discount, no_arbitrage_bounds, to_is_call

F, T, R = 24_000.0, 7 / 365, 0.065
STRIKES = np.arange(22_000.0, 26_001.0, 100.0)


@pytest.mark.parametrize("sigma", [0.08, 0.15, 0.40])
def test_put_call_parity(sigma):
    calls = black76_price(F, STRIKES, T, R, sigma, "C")
    puts = black76_price(F, STRIKES, T, R, sigma, "P")
    np.testing.assert_allclose(calls - puts, discount(R, T) * (F - STRIKES), atol=1e-8)


def test_atm_closed_form():
    # at K = F: call = D * F * (2 * N(sigma * sqrt(T) / 2) - 1)
    sigma = 0.13
    expected = discount(R, T) * F * (2 * norm.cdf(sigma * np.sqrt(T) / 2) - 1)
    assert black76_price(F, F, T, R, sigma, "CE") == pytest.approx(expected, rel=1e-12)


def test_prices_inside_bounds():
    for right in ("C", "P"):
        price = black76_price(F, STRIKES, T, R, 0.2, right)
        lower, upper = no_arbitrage_bounds(F, STRIKES, T, R, right)
        assert np.all(price >= lower - 1e-9)
        assert np.all(price <= upper)


def test_price_increases_with_sigma():
    sigmas = np.linspace(0.01, 3.0, 50)
    prices = black76_price(F, 24_500.0, T, R, sigmas, "C")
    assert np.all(np.diff(prices) > 0)


def test_right_names():
    assert to_is_call(["C", "ce", "Call", "P", "PE", "put"]).tolist() == [True, True, True, False, False, False]
    assert to_is_call(np.array([True, False])).tolist() == [True, False]
    with pytest.raises(ValueError):
        to_is_call(["X"])
