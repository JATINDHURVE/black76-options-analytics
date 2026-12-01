"""Black-76 Greeks in trader-friendly units.

    delta  change in option price per 1 point move in the FORWARD
           call:  D * N(d1)        put:  -D * N(-d1)
    gamma  change in delta per 1 point move in the forward
           D * n(d1) / (F * sigma * sqrt(T))          (same for call and put)
    vega   change in option price per 1 VOLATILITY POINT (sigma + 0.01)
           D * F * n(d1) * sqrt(T) / 100              (same for call and put)
    theta  change in option price per 1 CALENDAR DAY that passes
           [r * V - D * F * n(d1) * sigma / (2 * sqrt(T))] / 365
           where V is the option's own Black-76 price. Usually negative.

N is the standard normal CDF, n its density, D = exp(-r * T).

Delta and gamma are with respect to the forward, not the spot index. For an
index option the forward is what the option really depends on (see README).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from .pricing import FloatArray, RightLike, black76_price, d1_d2, discount, to_is_call

DAYS_PER_YEAR = 365.0


def delta(F: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
          right: RightLike) -> FloatArray:
    """Delta with respect to the forward."""
    is_call = to_is_call(right)
    D = discount(r, T)
    d1, _ = d1_d2(F, K, T, sigma)
    return np.where(is_call, D * norm.cdf(d1), -D * norm.cdf(-d1))


def gamma(F: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike) -> FloatArray:
    """Gamma with respect to the forward (identical for calls and puts)."""
    F, T, sigma = (np.asarray(x, dtype=float) for x in (F, T, sigma))
    d1, _ = d1_d2(F, K, T, sigma)
    return discount(r, T) * norm.pdf(d1) / (F * sigma * np.sqrt(T))


def vega(F: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike) -> FloatArray:
    """Vega per 1 volatility point (identical for calls and puts)."""
    F, T = np.asarray(F, dtype=float), np.asarray(T, dtype=float)
    d1, _ = d1_d2(F, K, T, sigma)
    return discount(r, T) * F * norm.pdf(d1) * np.sqrt(T) / 100.0


def theta(F: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
          right: RightLike) -> FloatArray:
    """Theta per calendar day (price change as one day of time passes)."""
    F, T, r, sigma = (np.asarray(x, dtype=float) for x in (F, T, r, sigma))
    value = black76_price(F, K, T, r, sigma, right)
    d1, _ = d1_d2(F, K, T, sigma)
    per_year = r * value - discount(r, T) * F * norm.pdf(d1) * sigma / (2.0 * np.sqrt(T))
    return per_year / DAYS_PER_YEAR


def all_greeks(F: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
               right: RightLike) -> dict[str, FloatArray]:
    """Price and all four Greeks in one dictionary."""
    return {
        "price": black76_price(F, K, T, r, sigma, right),
        "delta": delta(F, K, T, r, sigma, right),
        "gamma": gamma(F, K, T, r, sigma),
        "vega": vega(F, K, T, r, sigma),
        "theta": theta(F, K, T, r, sigma, right),
    }
