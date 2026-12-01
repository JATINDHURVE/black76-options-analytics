"""Enrich one option-chain snapshot with forward, implied vol, Greeks and flags.

Input: a DataFrame with one row per option of ONE expiry at ONE moment:

    strike               float
    right                'C'/'CE' or 'P'/'PE'
    price                last traded price (or mid quote)
    minutes_since_trade  optional; used for the staleness flag

Steps:
    1. time to expiry T (minutes to expiry / minutes per year)
    2. forward F from put-call parity (forward.parity_forward)
    3. Black-76 implied vol of every option (iv.implied_vol)
    4. reliability flags (below)
    5. one smile IV per strike from the out-of-the-money side (smile.otm_smile)
    6. Greeks at the smile IV, so a call and a put at the same strike use the
       same sigma and stay consistent with put-call parity

Reliability flags (True = a reason not to trust the IV):
    stale            no trade for more than `stale_minutes`
    low_price        price below `min_price` (tick-size noise; IV not solved)
    bound_violation  price outside the no-arbitrage bounds / sigma range
    final_window     expiry day at or after `final_window_start` (last 30 min)
    forward_unstable the parity forward estimates disagree by > `max_forward_dispersion`
    far_from_money   |ln(K/F)| > `max_abs_log_moneyness`
    low_vega         vega per vol point < `min_vega` (price barely moves with sigma,
                     so a 0.05 tick moves the IV a lot)
iv_reliable = IV exists and no flag is set.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .forward import ForwardEstimate, parity_forward
from .greeks import all_greeks, vega
from .iv import OK, SIGMA_MAX, SIGMA_MIN, implied_vol, iv_status
from .pricing import to_is_call
from .smile import otm_smile


@dataclass(frozen=True)
class ChainSettings:
    """All tunable thresholds in one place (defaults suit NSE index options)."""

    stale_minutes: float = 2.0
    min_price: float = 1.0
    max_abs_log_moneyness: float = 0.10
    min_vega: float = 0.10
    max_forward_dispersion: float = 10.0
    forward_strikes: int = 5
    forward_min_strikes: int = 3
    final_window_start: dt.time = dt.time(15, 0)
    expiry_time: dt.time = dt.time(15, 30)
    minutes_per_year: float = 525_600.0
    timezone: str = "Asia/Kolkata"
    sigma_min: float = SIGMA_MIN
    sigma_max: float = SIGMA_MAX


def _localise(ts: pd.Timestamp, tz: str) -> pd.Timestamp:
    """Attach the exchange time zone to a naive timestamp; convert an aware one."""
    ts = pd.Timestamp(ts)
    return ts.tz_localize(tz) if ts.tzinfo is None else ts.tz_convert(tz)


def time_to_expiry(now: pd.Timestamp | dt.datetime, expiry: dt.date,
                   settings: ChainSettings = ChainSettings()) -> float:
    """Years from `now` to expiry (calendar minutes / minutes per year).

    Naive timestamps are read as exchange time. Can be zero or negative after expiry.
    """
    now_ts = _localise(pd.Timestamp(now), settings.timezone)
    expiry_ts = _localise(pd.Timestamp(dt.datetime.combine(expiry, settings.expiry_time)), settings.timezone)
    minutes = (expiry_ts - now_ts).total_seconds() / 60.0
    return minutes / settings.minutes_per_year


def _forward_from_chain(df: pd.DataFrame, T: float, r: float, settings: ChainSettings) -> ForwardEstimate:
    """Pivot calls and puts side by side per strike and run the parity forward."""
    wide = df.pivot_table(index="strike", columns="is_call", values=["price", "stale"], aggfunc="first")
    if ("price", True) not in wide.columns or ("price", False) not in wide.columns:
        return ForwardEstimate(float("nan"), 0, float("nan"))
    usable = ~(wide[("stale", True)].fillna(True).astype(bool) | wide[("stale", False)].fillna(True).astype(bool))
    return parity_forward(wide.index.to_numpy(), wide[("price", True)].to_numpy(), wide[("price", False)].to_numpy(),
                          T, r, n_closest=settings.forward_strikes, min_strikes=settings.forward_min_strikes,
                          min_price=settings.min_price, usable=usable.to_numpy())


def _add_smile(df: pd.DataFrame, forward: float) -> pd.DataFrame:
    """Attach iv_smile and iv_filled (one value per strike, shared by call and put)."""
    calls = df[df["is_call"]].set_index("strike")
    puts = df[~df["is_call"]].set_index("strike")
    strikes = np.array(sorted(set(calls.index) | set(puts.index)), dtype=float)
    smile, filled = otm_smile(
        strikes, forward,
        call_iv=calls["iv"].reindex(strikes).to_numpy(), put_iv=puts["iv"].reindex(strikes).to_numpy(),
        call_ok=calls["iv_reliable"].reindex(strikes).fillna(False).to_numpy(dtype=bool),
        put_ok=puts["iv_reliable"].reindex(strikes).fillna(False).to_numpy(dtype=bool))
    per_strike = pd.DataFrame({"strike": strikes, "iv_smile": smile, "iv_filled": filled})
    return df.merge(per_strike, on="strike", how="left")


def enrich_chain(chain: pd.DataFrame, now: pd.Timestamp | dt.datetime, expiry: dt.date, r: float,
                 settings: ChainSettings = ChainSettings()) -> tuple[pd.DataFrame, ForwardEstimate]:
    """Add forward, IV, smile IV, Greeks and reliability flags to one chain snapshot.

    Returns the enriched copy and the forward estimate. The input is not modified.
    """
    df = chain.copy().reset_index(drop=True)
    df["is_call"] = to_is_call(df["right"].to_numpy())
    T = time_to_expiry(now, expiry, settings)
    df["T"] = T

    if "minutes_since_trade" in df.columns:
        df["stale"] = ~(df["minutes_since_trade"] <= settings.stale_minutes)   # NaN (never traded) -> stale
    else:
        df["stale"] = False
    df["low_price"] = df["price"] < settings.min_price

    fwd = _forward_from_chain(df, T, r, settings) if T > 0 else ForwardEstimate(float("nan"), 0, float("nan"))
    F = fwd.forward
    df["forward"] = F
    K, price, is_call = df["strike"].to_numpy(float), df["price"].to_numpy(float), df["is_call"].to_numpy()

    status = iv_status(price, F, K, T, r, is_call, settings.sigma_min, settings.sigma_max)
    df["iv_status"] = status
    iv = implied_vol(price, F, K, T, r, is_call, settings.sigma_min, settings.sigma_max)
    df["iv"] = np.where(df["low_price"], np.nan, iv)

    now_local = _localise(pd.Timestamp(now), settings.timezone)
    df["bound_violation"] = np.isfinite(F) & (status != OK) & (T > 0)
    df["final_window"] = (now_local.date() == expiry) and (now_local.time() >= settings.final_window_start)
    df["forward_unstable"] = (not fwd.ok) or (fwd.dispersion > settings.max_forward_dispersion)
    df["log_moneyness"] = np.log(K / F) if fwd.ok else np.nan
    df["far_from_money"] = ~(np.abs(df["log_moneyness"]) <= settings.max_abs_log_moneyness)
    with np.errstate(invalid="ignore", divide="ignore"):
        own_vega = vega(F, K, T, r, df["iv"].to_numpy(float))
    df["low_vega"] = np.isfinite(own_vega) & (own_vega < settings.min_vega)

    flags = ["stale", "low_price", "bound_violation", "final_window", "forward_unstable", "far_from_money", "low_vega"]
    df["iv_reliable"] = df["iv"].notna() & ~df[flags].any(axis=1)

    if fwd.ok:
        df = _add_smile(df, F)
    else:
        df["iv_smile"], df["iv_filled"] = np.nan, False

    # Greeks at the smile IV, only inside the moneyness limit
    has_sigma = df["iv_smile"].notna() & ~df["far_from_money"] & (T > 0)
    for col in ("model_price", "delta", "gamma", "vega", "theta"):
        df[col] = np.nan
    if has_sigma.any():
        sub = df.loc[has_sigma]
        g = all_greeks(F, sub["strike"].to_numpy(float), T, r, sub["iv_smile"].to_numpy(float), sub["is_call"].to_numpy())
        df.loc[has_sigma, "model_price"] = g["price"]
        for col in ("delta", "gamma", "vega", "theta"):
            df.loc[has_sigma, col] = g[col]
    return df, fwd
