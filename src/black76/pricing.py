"""Black-76 option prices and no-arbitrage bounds.

Black-76 prices a European option on a FORWARD (or futures) price F:

    D  = exp(-r * T)                         discount factor
    d1 = [ln(F / K) + 0.5 * sigma^2 * T] / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    call = D * [F * N(d1) - K * N(d2)]
    put  = D * [K * N(-d2) - F * N(-d1)]

Units used everywhere in this package:
    F, K    index points
    T       years (calendar time)
    r       continuously compounded annual rate, decimal (0.065 = 6.5%)
    sigma   annualised volatility, decimal (0.12 = 12%)

All functions accept scalars or NumPy arrays and broadcast them together.
"""
from __future__ import annotations

from typing import Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

FloatArray = NDArray[np.float64]
RightLike = Union[str, bool, ArrayLike]

_CALL_NAMES = {"C", "CE", "CALL"}
_PUT_NAMES = {"P", "PE", "PUT"}


def to_is_call(right: RightLike) -> NDArray[np.bool_]:
    """Turn option rights into a boolean array (True = call).

    Accepts booleans or strings such as 'C', 'CE', 'call', 'P', 'PE', 'put'
    (case does not matter). Raises ValueError on anything else.
    """
    arr = np.asarray(right)
    if arr.dtype == bool:
        return arr
    upper = np.char.upper(np.char.strip(arr.astype(str)))
    is_call = np.isin(upper, list(_CALL_NAMES))
    is_put = np.isin(upper, list(_PUT_NAMES))
    if not np.all(is_call | is_put):
        bad = np.unique(arr[~(is_call | is_put)])
        raise ValueError(f"unknown option right(s): {bad.tolist()}")
    return is_call


def discount(r: ArrayLike, T: ArrayLike) -> FloatArray:
    """Discount factor exp(-r * T)."""
    return np.exp(-np.asarray(r, dtype=float) * np.asarray(T, dtype=float))


def d1_d2(F: ArrayLike, K: ArrayLike, T: ArrayLike, sigma: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Return (d1, d2) of the Black-76 formula."""
    F, K, T, sigma = (np.asarray(x, dtype=float) for x in (F, K, T, sigma))
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def black76_price(F: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike,
                  sigma: ArrayLike, right: RightLike) -> FloatArray:
    """Black-76 price of a European call or put on a forward."""
    is_call = to_is_call(right)
    D = discount(r, T)
    d1, d2 = d1_d2(F, K, T, sigma)
    F, K = np.asarray(F, dtype=float), np.asarray(K, dtype=float)
    call = D * (F * norm.cdf(d1) - K * norm.cdf(d2))
    put = D * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    return np.where(is_call, call, put)


def no_arbitrage_bounds(F: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike,
                        right: RightLike) -> tuple[FloatArray, FloatArray]:
    """Lower and upper price bounds that any arbitrage-free price must respect.

    call:  D * max(F - K, 0)  <  price  <  D * F
    put:   D * max(K - F, 0)  <  price  <  D * K

    The lower bound is the discounted intrinsic value. A market price at or
    below it has zero (or negative) time value, so no volatility explains it.
    """
    is_call = to_is_call(right)
    D = discount(r, T)
    F, K = np.asarray(F, dtype=float), np.asarray(K, dtype=float)
    lower = np.where(is_call, D * np.maximum(F - K, 0.0), D * np.maximum(K - F, 0.0))
    upper = np.where(is_call, D * F, D * K)
    return lower, upper
