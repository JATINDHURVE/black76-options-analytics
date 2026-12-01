"""Black-76 implied volatility: Newton's method with a bisection safeguard.

Why both methods:
- Newton converges in a handful of steps when vega is healthy (near the money).
- Newton can overshoot or divide by a tiny vega (deep in/out of the money, or
  minutes before expiry). The Black-76 price is strictly increasing in sigma,
  so we can keep a bracket [lo, hi] that always contains the answer. Any
  Newton step that leaves the bracket is replaced by the bracket midpoint.
  The bracket halves at least every other step, so the solver always ends.

The solver is vectorised: it works on a whole chain at once and only keeps
iterating the options that have not converged yet.

Options that cannot have an implied volatility come back as NaN:
- T <= 0, non-positive F or K, non-finite inputs;
- price outside the no-arbitrage bounds (zero or negative time value, or a
  price above the upper bound);
- price outside [price(sigma_min), price(sigma_max)], i.e. the answer would
  lie outside the allowed sigma range.
`iv_status` tells you which of these applied.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from .pricing import FloatArray, RightLike, black76_price, d1_d2, discount, no_arbitrage_bounds, to_is_call

SIGMA_MIN = 0.001
SIGMA_MAX = 5.0

# status codes returned by iv_status
OK = "ok"
BAD_INPUT = "bad_input"
NO_TIME_VALUE = "no_time_value"
ABOVE_UPPER_BOUND = "above_upper_bound"
OUTSIDE_SIGMA_RANGE = "outside_sigma_range"


def _broadcast(*arrays: ArrayLike) -> list[FloatArray]:
    """Broadcast inputs to one shape and return 1-D float copies."""
    out = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in arrays))
    return [np.array(a, dtype=float).ravel() for a in out]


def iv_status(price: ArrayLike, F: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike,
              right: RightLike, sigma_min: float = SIGMA_MIN, sigma_max: float = SIGMA_MAX) -> np.ndarray:
    """Say, per option, whether an implied volatility can exist (see module docstring)."""
    shape = np.broadcast_shapes(*(np.shape(x) for x in (price, F, K, T, r, right)))
    p, f, k, t, rr = _broadcast(price, F, K, T, r)
    is_call = np.broadcast_to(to_is_call(right), shape).ravel()

    status = np.full(p.shape, OK, dtype=object)
    good = np.isfinite(p) & np.isfinite(f) & np.isfinite(k) & np.isfinite(t) & np.isfinite(rr)
    good &= (t > 0) & (f > 0) & (k > 0) & (p > 0)
    status[~good] = BAD_INPUT

    lower, upper = no_arbitrage_bounds(f, k, np.where(good, t, 1.0), rr, is_call)
    status[good & (p <= lower)] = NO_TIME_VALUE
    status[good & (p >= upper)] = ABOVE_UPPER_BOUND

    inside = status == OK
    if inside.any():
        t_ok = np.where(inside, t, 1.0)
        p_lo = black76_price(f, k, t_ok, rr, sigma_min, is_call)
        p_hi = black76_price(f, k, t_ok, rr, sigma_max, is_call)
        status[inside & ((p < p_lo) | (p > p_hi))] = OUTSIDE_SIGMA_RANGE
    return status.reshape(shape)


def implied_vol(price: ArrayLike, F: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike,
                right: RightLike, sigma_min: float = SIGMA_MIN, sigma_max: float = SIGMA_MAX,
                tol: float = 1e-10, max_iter: int = 100) -> FloatArray:
    """Black-76 implied volatility for one option or a whole chain.

    Parameters
    ----------
    price : market option price (same units as F and K)
    F, K, T, r : forward, strike, years to expiry, continuous rate
    right : 'C'/'CE'/'call' or 'P'/'PE'/'put' (or booleans, True = call)
    sigma_min, sigma_max : search range for sigma
    tol : stop when |model price - market price| <= tol * price (relative)
    max_iter : safety cap on iterations

    Returns
    -------
    Array of implied volatilities (decimal), NaN where none exists.
    """
    shape = np.broadcast_shapes(*(np.shape(x) for x in (price, F, K, T, r, right)))
    p, f, k, t, rr = _broadcast(price, F, K, T, r)
    is_call = np.broadcast_to(to_is_call(right), shape).ravel()

    out = np.full(p.shape, np.nan)
    solvable = iv_status(p, f, k, t, rr, is_call, sigma_min, sigma_max) == OK
    idx = np.flatnonzero(solvable)
    if idx.size == 0:
        return out.reshape(shape)

    # work only on the solvable options
    p, f, k, t, rr, is_call = p[idx], f[idx], k[idx], t[idx], rr[idx], is_call[idx]
    lo = np.full(idx.size, sigma_min)
    hi = np.full(idx.size, sigma_max)
    sigma = np.clip(np.full(idx.size, 0.3), sigma_min, sigma_max)
    done = np.zeros(idx.size, dtype=bool)

    for _ in range(max_iter):
        a = np.flatnonzero(~done)
        if a.size == 0:
            break
        diff = black76_price(f[a], k[a], t[a], rr[a], sigma[a], is_call[a]) - p[a]

        converged = np.abs(diff) <= tol * p[a]
        done[a[converged]] = True
        a, diff = a[~converged], diff[~converged]
        if a.size == 0:
            break

        # keep the bracket around the root: price too high -> sigma too high
        too_high = diff > 0
        hi[a[too_high]] = sigma[a[too_high]]
        lo[a[~too_high]] = sigma[a[~too_high]]

        # Newton step; fall back to bisection if it leaves the bracket
        d1, _ = d1_d2(f[a], k[a], t[a], sigma[a])
        vega_raw = discount(rr[a], t[a]) * f[a] * norm.pdf(d1) * np.sqrt(t[a])
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = sigma[a] - diff / vega_raw
        midpoint = 0.5 * (lo[a] + hi[a])
        use_newton = np.isfinite(newton) & (newton > lo[a]) & (newton < hi[a])
        sigma[a] = np.where(use_newton, newton, midpoint)

        # bracket collapsed to machine precision: accept the midpoint
        tiny = (hi[a] - lo[a]) <= 1e-14 * np.maximum(hi[a], 1.0)
        done[a[tiny]] = True

    out[idx] = np.where(done, sigma, np.nan)
    return out.reshape(shape)
