"""End-to-end demo on a SYNTHETIC Nifty-like weekly chain (no market data needed).

1. Pick a "true" forward and a "true" volatility smile.
2. Price every call and put with Black-76, then add quote noise, round to the
   0.05 tick and mark a few quotes as stale -- like a real snapshot.
3. Hand only the noisy prices to `enrich_chain` and see how well it recovers
   the forward, the smile and the Greeks.
4. Time the vectorised IV solver on 200,000 random options.
5. Save one chart: true smile vs recovered IV -> docs/smile_true_vs_recovered.png

Run from the repository root:   python examples/demo.py
"""
from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from black76 import black76_price, enrich_chain, implied_vol, time_to_expiry  # noqa: E402

RATE = 0.065                       # continuous annual rate
EXPIRY = dt.date(2026, 6, 9)       # a Tuesday weekly expiry (synthetic)
NOW = pd.Timestamp("2026-06-05 11:00")
TRUE_FORWARD = 24_083.4
TICK = 0.05
SEED = 42


def true_vol(strikes: np.ndarray, forward: float = TRUE_FORWARD) -> np.ndarray:
    """A typical index smile: higher vol for low strikes (skew) plus some curvature."""
    k = np.log(strikes / forward)
    return 0.115 - 0.40 * k + 5.0 * k**2


def synthetic_chain(rng: np.random.Generator) -> pd.DataFrame:
    """Noisy, tick-rounded call and put prices for strikes every 50 points."""
    strikes = np.arange(22_500.0, 25_701.0, 50.0)
    T = time_to_expiry(NOW, EXPIRY)
    frames = []
    for right in ("C", "P"):
        clean = black76_price(TRUE_FORWARD, strikes, T, RATE, true_vol(strikes), right)
        noisy = clean + rng.normal(0.0, 0.15, strikes.size)          # quote noise
        price = np.maximum(np.round(noisy / TICK) * TICK, TICK)        # tick grid, never below one tick
        stale = rng.random(strikes.size) < 0.05                        # ~5% not traded recently
        minutes = np.where(stale, rng.integers(3, 30, strikes.size), rng.integers(0, 2, strikes.size))
        frames.append(pd.DataFrame({"strike": strikes, "right": right, "price": price,
                                    "minutes_since_trade": minutes.astype(float)}))
    return pd.concat(frames, ignore_index=True)


def print_summary(out: pd.DataFrame, fwd) -> None:
    """Forward, reliability counts, IV error and a small Greeks table."""
    print(f"Forward: true {TRUE_FORWARD:,.2f}  recovered {fwd.forward:,.2f}  "
          f"(error {fwd.forward - TRUE_FORWARD:+.2f} pts, {fwd.n_used} strikes, spread {fwd.dispersion:.2f})")
    reliable = out["iv_reliable"]
    print(f"Options: {len(out)}  IV solved: {out['iv'].notna().sum()}  reliable: {reliable.sum()}")
    for flag in ("stale", "low_price", "bound_violation", "far_from_money", "low_vega"):
        print(f"  flagged {flag:<16} {int(out[flag].sum())}")
    otm = ((out["strike"] >= fwd.forward) & out["is_call"]) | ((out["strike"] < fwd.forward) & ~out["is_call"])
    for name, mask in (("out-of-the-money", reliable & otm), ("in-the-money", reliable & ~otm)):
        err = (out.loc[mask, "iv"] - true_vol(out.loc[mask, "strike"].to_numpy())) * 100
        print(f"IV error, reliable {name:<16} options ({mask.sum():>2}): RMS {np.sqrt((err**2).mean()):.3f} "
              f"vol pts, max |err| {err.abs().max():.3f}")
    print("  (same quote noise, but an in-the-money price is mostly intrinsic value, so the noise is a")
    print("   bigger share of its time value -> the smile uses the out-of-the-money side)")

    atm = round(fwd.forward / 50) * 50
    near = out[(out["strike"].between(atm - 200, atm + 200))
               & (((out["strike"] >= fwd.forward) & (out["right"] == "C"))
                  | ((out["strike"] < fwd.forward) & (out["right"] == "P")))]
    table = near[["strike", "right", "price", "iv", "iv_smile", "delta", "gamma", "vega", "theta"]].copy()
    table.insert(4, "true_iv", true_vol(table["strike"].to_numpy()))
    for col in ("iv", "iv_smile", "true_iv"):
        table[col] = (table[col] * 100).round(2)
    print("\nOut-of-the-money options near the money (IV in %; Greeks per 1 unit of the index,\n multiply by the lot size for one lot; theta per calendar day):")
    print(table.round({"delta": 3, "gamma": 5, "vega": 2, "theta": 2}).to_string(index=False))


def benchmark(rng: np.random.Generator, n: int = 200_000) -> None:
    """Time the vectorised solver on random options and check the round trip."""
    K = rng.uniform(21_000, 27_000, n)
    T = rng.uniform(30 / 525_600, 60 / 365, n)
    sigma = rng.uniform(0.05, 0.8, n)
    right = np.where(rng.random(n) < 0.5, "C", "P")
    price = black76_price(TRUE_FORWARD, K, T, RATE, sigma, right)
    start = time.perf_counter()
    iv = implied_vol(price, TRUE_FORWARD, K, T, RATE, right)
    seconds = time.perf_counter() - start
    solved = np.isfinite(iv)
    back = black76_price(TRUE_FORWARD, K[solved], T[solved], RATE, iv[solved], right[solved])
    worst = np.max(np.abs(back - price[solved]))
    print(f"\nSolver: {n:,} options in {seconds:.2f} s, {solved.sum():,} solved "
          f"(the rest have no time value at float precision), worst price round-trip error {worst:.1e}")


def save_chart(out: pd.DataFrame, forward: float, path: Path) -> None:
    """True smile vs the recovered IV of each option (OTM side highlighted)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = np.linspace(out["strike"].min(), out["strike"].max(), 400)
    otm = out[((out["strike"] >= forward) & (out["right"] == "C")) | ((out["strike"] < forward) & (out["right"] == "P"))]
    good, bad = otm[otm["iv_reliable"]], otm[~otm["iv_reliable"] & otm["iv"].notna()]
    itm = out[~out.index.isin(otm.index) & out["iv"].notna()]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    ax.plot(grid, true_vol(grid) * 100, color="0.2", lw=1.5, label="true smile (input)")
    ax.scatter(itm["strike"], itm["iv"] * 100, s=14, color="0.75", label="in-the-money IV (not used)", zorder=2)
    ax.scatter(good["strike"], good["iv"] * 100, s=18, color="tab:blue", label="out-of-the-money IV, reliable", zorder=3)
    ax.scatter(bad["strike"], bad["iv"] * 100, s=28, marker="x", color="tab:red", label="out-of-the-money IV, flagged", zorder=3)
    ax.axvline(forward, color="0.6", ls="--", lw=1)
    ax.text(forward, ax.get_ylim()[1], " forward", va="top", color="0.4", fontsize=9)
    ax.set_xlabel("strike")
    ax.set_ylabel("implied volatility (%)")
    ax.set_title("Synthetic weekly chain: Black-76 IV recovered from noisy, tick-rounded prices")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"\nChart saved: {path.relative_to(ROOT)}")


def main() -> None:
    rng = np.random.default_rng(SEED)
    chain = synthetic_chain(rng)
    out, fwd = enrich_chain(chain, NOW, EXPIRY, RATE)
    print_summary(out, fwd)
    benchmark(rng)
    save_chart(out, fwd.forward, ROOT / "docs" / "smile_true_vs_recovered.png")


if __name__ == "__main__":
    main()
