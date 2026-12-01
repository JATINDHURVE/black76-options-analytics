"""Forward from put-call parity."""
import numpy as np
import pytest

from black76 import black76_price, parity_forward

R, T = 0.065, 4 / 365
STRIKES = np.arange(23_000.0, 25_001.0, 50.0)


def _chain(F, sigma=0.13):
    return (black76_price(F, STRIKES, T, R, sigma, "C"), black76_price(F, STRIKES, T, R, sigma, "P"))


def test_exact_recovery_on_clean_prices():
    calls, puts = _chain(24_037.5)
    est = parity_forward(STRIKES, calls, puts, T, R)
    assert est.ok and est.n_used == 5
    assert est.forward == pytest.approx(24_037.5, abs=1e-8)
    assert est.dispersion == pytest.approx(0.0, abs=1e-8)


def test_recovery_with_tick_rounding_and_noise():
    rng = np.random.default_rng(7)
    calls, puts = _chain(24_112.3)
    calls = np.round((calls + rng.normal(0, 0.3, calls.size)) / 0.05) * 0.05
    puts = np.round((puts + rng.normal(0, 0.3, puts.size)) / 0.05) * 0.05
    est = parity_forward(STRIKES, calls, puts, T, R)
    assert abs(est.forward - 24_112.3) < 1.0


def test_one_bad_quote_does_not_move_the_median():
    calls, puts = _chain(24_000.0)
    atm = np.argmin(np.abs(STRIKES - 24_000.0))
    calls = calls.copy()
    calls[atm] += 40.0            # one wrong print at the money
    est = parity_forward(STRIKES, calls, puts, T, R)
    assert abs(est.forward - 24_000.0) < 0.5
    assert est.dispersion > 30    # ...but the disagreement is visible


def test_needs_minimum_strikes():
    calls, puts = _chain(24_000.0)
    usable = np.zeros(STRIKES.size, dtype=bool)
    usable[:2] = True
    assert not parity_forward(STRIKES, calls, puts, T, R, usable=usable).ok


def test_cheap_options_are_skipped():
    calls, puts = _chain(24_000.0)
    est = parity_forward(STRIKES, calls, puts, T, R, min_price=1e6)
    assert not est.ok and est.n_used == 0


def test_expired_returns_nan():
    calls, puts = _chain(24_000.0)
    assert not parity_forward(STRIKES, calls, puts, 0.0, R).ok
