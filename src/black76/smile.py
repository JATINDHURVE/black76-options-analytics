"""One volatility per strike: the out-of-the-money (OTM) smile.

At each strike there is a call IV and a put IV. In theory they are equal
(put-call parity); in practice the in-the-money side is less liquid and its
time value is a small part of a large price, so its IV is noisier. The smile
therefore takes:

    K < F   -> put IV    (the put is OTM)
    K > F   -> call IV   (the call is OTM)
    K ~ F   -> average of both (within half a strike step of the forward)

Gaps (an OTM option with no reliable IV) are filled with a natural cubic
spline in log-moneyness ln(K/F), using only reliable points. The spline is
used only BETWEEN the outermost reliable strikes: no extrapolation, so the
wings stay NaN rather than invented.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline

from .pricing import FloatArray


def otm_smile(strikes: ArrayLike, forward: float, call_iv: ArrayLike, put_iv: ArrayLike,
              call_ok: ArrayLike | None = None, put_ok: ArrayLike | None = None,
              min_points_for_spline: int = 5) -> tuple[FloatArray, np.ndarray]:
    """Build the OTM smile for one expiry at one moment.

    Parameters
    ----------
    strikes : sorted or unsorted unique strikes
    forward : the expiry's forward price
    call_iv, put_iv : implied vols per strike (NaN where missing)
    call_ok, put_ok : optional reliability masks (default: IV is finite)
    min_points_for_spline : fewer reliable points than this -> no gap filling

    Returns
    -------
    (smile_iv, filled) : smile IV per strike, and a boolean mask that is True
    where the value came from the spline rather than a market IV.
    """
    K = np.asarray(strikes, dtype=float)
    c_iv = np.asarray(call_iv, dtype=float)
    p_iv = np.asarray(put_iv, dtype=float)
    c_ok = np.isfinite(c_iv) if call_ok is None else np.asarray(call_ok, dtype=bool) & np.isfinite(c_iv)
    p_ok = np.isfinite(p_iv) if put_ok is None else np.asarray(put_ok, dtype=bool) & np.isfinite(p_iv)

    steps = np.diff(np.unique(K))
    half_step = steps.min() / 2.0 if steps.size else 0.0
    near_atm = np.abs(K - forward) < half_step

    smile = np.full(K.shape, np.nan)
    smile = np.where((K < forward) & p_ok, p_iv, smile)
    smile = np.where((K > forward) & c_ok, c_iv, smile)
    both = near_atm & c_ok & p_ok
    smile = np.where(both, 0.5 * (c_iv + p_iv), smile)

    filled = np.zeros(K.shape, dtype=bool)
    known = np.isfinite(smile)
    if known.sum() >= min_points_for_spline:
        x_known = np.log(K[known] / forward)
        order = np.argsort(x_known)
        spline = CubicSpline(x_known[order], smile[known][order], bc_type="natural")
        x_all = np.log(K / forward)
        gap = ~known & (x_all >= x_known.min()) & (x_all <= x_known.max())
        smile = np.where(gap, spline(x_all), smile)
        filled = gap
    return smile, filled
