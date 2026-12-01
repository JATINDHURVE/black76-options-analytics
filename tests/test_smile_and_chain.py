"""OTM smile and whole-chain enrichment on a synthetic chain."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from black76 import ChainSettings, black76_price, enrich_chain, otm_smile, time_to_expiry

R = 0.065
EXPIRY = dt.date(2026, 6, 9)
NOW = pd.Timestamp("2026-06-05 11:00")        # naive = exchange time
F_TRUE = 24_080.0
STRIKES = np.arange(22_800.0, 25_401.0, 50.0)


def true_vol(K, F=F_TRUE):
    k = np.log(K / F)
    return 0.12 - 0.35 * k + 4.0 * k**2


def make_chain(now=NOW):
    T = time_to_expiry(now, EXPIRY)
    rows = []
    for right in ("C", "P"):
        price = black76_price(F_TRUE, STRIKES, T, R, true_vol(STRIKES), right)
        rows.append(pd.DataFrame({"strike": STRIKES, "right": right, "price": np.round(price, 6),
                                  "minutes_since_trade": 0.0}))
    return pd.concat(rows, ignore_index=True)


def test_time_to_expiry():
    # 4 days and 4.5 hours = 6,030 minutes
    assert time_to_expiry(NOW, EXPIRY) == pytest.approx(6_030 / 525_600)
    aware = pd.Timestamp("2026-06-05 05:30", tz="UTC")   # 11:00 India time
    assert time_to_expiry(aware, EXPIRY) == pytest.approx(6_030 / 525_600)


def test_otm_smile_picks_otm_side_and_fills_inside_only():
    K = np.arange(23_000.0, 25_001.0, 100.0)
    call_iv = np.full(K.size, 0.30)                  # ITM calls: wrong on purpose
    put_iv = np.full(K.size, 0.40)                   # ITM puts: wrong on purpose
    call_iv[K > 24_000] = true_vol(K[K > 24_000], 24_000.0)
    put_iv[K < 24_000] = true_vol(K[K < 24_000], 24_000.0)
    call_iv[K == 24_000] = put_iv[K == 24_000] = 0.12
    put_iv[K == 23_500] = np.nan                     # a gap inside
    put_iv[K == 23_000] = np.nan                     # a gap at the edge
    smile, filled = otm_smile(K, 24_000.0, call_iv, put_iv)
    assert smile[K == 24_000][0] == pytest.approx(0.12)
    np.testing.assert_allclose(smile[K > 24_000], true_vol(K[K > 24_000], 24_000.0))
    assert filled[K == 23_500][0] and smile[K == 23_500][0] == pytest.approx(true_vol(23_500.0, 24_000.0), abs=2e-3)
    assert np.isnan(smile[K == 23_000][0]) and not filled[K == 23_000][0]


def test_enrich_recovers_forward_and_smile():
    out, fwd = enrich_chain(make_chain(), NOW, EXPIRY, R)
    assert fwd.forward == pytest.approx(F_TRUE, abs=1e-3)
    good = out["iv_reliable"]
    assert good.sum() > 40
    np.testing.assert_allclose(out.loc[good, "iv"], true_vol(out.loc[good, "strike"].to_numpy()), atol=1e-5)
    # Greeks exist near the money and calls/puts share one sigma per strike
    atm = out[out["strike"] == 24_100.0]
    assert atm["iv_smile"].nunique() == 1
    assert atm["delta"].notna().all()


def test_flags():
    chain = make_chain()
    chain.loc[(chain["strike"] == 24_500.0) & (chain["right"] == "C"), "minutes_since_trade"] = 5.0
    chain.loc[(chain["strike"] == 23_000.0) & (chain["right"] == "C"), "price"] = 1.0     # below intrinsic
    out, _ = enrich_chain(chain, NOW, EXPIRY, R)
    row = lambda k, r: out[(out["strike"] == k) & (out["right"] == r)].iloc[0]     # noqa: E731
    assert row(24_500.0, "C")["stale"] and not row(24_500.0, "C")["iv_reliable"]
    assert row(23_000.0, "C")["bound_violation"] and np.isnan(row(23_000.0, "C")["iv"])
    assert row(25_400.0, "C")["low_price"] and np.isnan(row(25_400.0, "C")["iv"])


def test_final_window_on_expiry_day():
    late = pd.Timestamp("2026-06-09 15:10")
    out, _ = enrich_chain(make_chain(late), late, EXPIRY, R)
    assert out["final_window"].all() and not out["iv_reliable"].any()


def test_no_forward_when_everything_is_stale():
    chain = make_chain()
    chain["minutes_since_trade"] = 10.0
    out, fwd = enrich_chain(chain, NOW, EXPIRY, R)
    assert not fwd.ok
    assert out["iv"].isna().all() and out["delta"].isna().all()


def test_custom_settings():
    settings = ChainSettings(max_abs_log_moneyness=0.02)
    out, _ = enrich_chain(make_chain(), NOW, EXPIRY, R, settings)
    far = out[np.abs(np.log(out["strike"] / F_TRUE)) > 0.02]
    assert far["far_from_money"].all() and far["delta"].isna().all()
