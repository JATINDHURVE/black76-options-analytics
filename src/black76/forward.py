"""Implied forward price from put-call parity.

For European options on the same expiry and strike K:

    C - P = D * (F - K)     =>     F = K + exp(r * T) * (C - P)

Every strike with a live call AND put gives one estimate F_K. Strikes near
the money (smallest |C - P|) are the most liquid and least affected by
rounding, so the forward is the MEDIAN of the F_K of the `n_closest`
strikes with the smallest |C - P|. The median ignores one bad quote.

Why not use the spot index? An index option settles on the index, but its
price before expiry reflects the forward: spot plus carry minus expected
dividends. Taking the forward from the option prices themselves means no
dividend or futures-basis assumption is needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class ForwardEstimate:
    """Result of `parity_forward`."""

    forward: float          # NaN if there were not enough usable strikes
    n_used: int             # strikes that went into the median
    dispersion: float       # max(F_K) - min(F_K) over those strikes (NaN if none)

    @property
    def ok(self) -> bool:
        """True when a forward was found."""
        return bool(np.isfinite(self.forward))


def parity_forward(strikes: ArrayLike, call_prices: ArrayLike, put_prices: ArrayLike,
                   T: float, r: float, n_closest: int = 5, min_strikes: int = 3,
                   min_price: float = 1.0, usable: ArrayLike | None = None) -> ForwardEstimate:
    """Estimate the forward of one expiry from call and put prices at the same strikes.

    Parameters
    ----------
    strikes, call_prices, put_prices : one value per strike (NaN = no price)
    T, r : years to expiry and continuous rate
    n_closest : how many strikes (smallest |C - P|) go into the median
    min_strikes : fewer usable strikes than this -> forward is NaN
    min_price : skip strikes where the call or the put is cheaper than this
        (tick-size noise dominates very cheap options)
    usable : optional boolean mask, e.g. False where a quote is stale
    """
    K = np.asarray(strikes, dtype=float)
    C = np.asarray(call_prices, dtype=float)
    P = np.asarray(put_prices, dtype=float)
    keep = np.isfinite(K) & np.isfinite(C) & np.isfinite(P) & (C >= min_price) & (P >= min_price)
    if usable is not None:
        keep &= np.asarray(usable, dtype=bool)
    if T <= 0 or keep.sum() < min_strikes:
        return ForwardEstimate(float("nan"), int(keep.sum()), float("nan"))

    K, C, P = K[keep], C[keep], P[keep]
    f_k = K + np.exp(r * T) * (C - P)
    nearest = np.argsort(np.abs(C - P), kind="stable")[:n_closest]
    chosen = f_k[nearest]
    return ForwardEstimate(float(np.median(chosen)), int(chosen.size), float(chosen.max() - chosen.min()))
