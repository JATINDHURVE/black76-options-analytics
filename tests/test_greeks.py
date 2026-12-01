"""Greeks against central finite differences of the price formula."""
import numpy as np
import pytest

from black76 import all_greeks, black76_price

R = 0.065
CASES = [
    # F,        K,        days, sigma, right
    (24_000.0, 24_000.0, 7, 0.12, "C"),
    (24_000.0, 23_500.0, 7, 0.15, "P"),
    (24_000.0, 24_800.0, 2, 0.18, "C"),
    (54_000.0, 51_000.0, 25, 0.16, "P"),
    (80_000.0, 81_000.0, 0.5, 0.20, "C"),
]


@pytest.mark.parametrize("F, K, days, sigma, right", CASES)
def test_greeks_match_finite_differences(F, K, days, sigma, right):
    T = days / 365
    g = all_greeks(F, K, T, R, sigma, right)

    def px(f=F, t=T, s=sigma):
        return float(black76_price(f, K, t, R, s, right))

    h = 1e-3 * F * sigma * np.sqrt(T)   # step scaled to the width of the distribution
    fd_delta = (px(f=F + h) - px(f=F - h)) / (2 * h)
    fd_gamma = (px(f=F + h) - 2 * px() + px(f=F - h)) / h**2
    fd_vega = (px(s=sigma + 1e-4) - px(s=sigma - 1e-4)) / 2e-4 / 100   # per vol point
    dt = 1e-5
    fd_theta = -(px(t=T + dt) - px(t=T - dt)) / (2 * dt) / 365         # per calendar day

    assert float(g["delta"]) == pytest.approx(fd_delta, rel=1e-5, abs=1e-8)
    assert float(g["gamma"]) == pytest.approx(fd_gamma, rel=1e-3, abs=1e-9)
    assert float(g["vega"]) == pytest.approx(fd_vega, rel=1e-5)
    assert float(g["theta"]) == pytest.approx(fd_theta, rel=1e-4)


def test_call_put_delta_relation():
    # call delta - put delta = discount factor (Black-76)
    T = 10 / 365
    c = all_greeks(24_000.0, 24_300.0, T, R, 0.14, "C")
    p = all_greeks(24_000.0, 24_300.0, T, R, 0.14, "P")
    assert float(c["delta"] - p["delta"]) == pytest.approx(np.exp(-R * T), rel=1e-12)
    assert float(c["gamma"]) == pytest.approx(float(p["gamma"]))
    assert float(c["vega"]) == pytest.approx(float(p["vega"]))


def test_signs_and_units():
    g = all_greeks(24_000.0, 24_000.0, 7 / 365, R, 0.12, "C")
    assert 0.45 < float(g["delta"]) < 0.55
    assert float(g["gamma"]) > 0 and float(g["vega"]) > 0 and float(g["theta"]) < 0
    # one-day theta of a 7-day ATM option is roughly price / (2 * 7)
    assert float(-g["theta"]) == pytest.approx(float(g["price"]) / 14, rel=0.1)
