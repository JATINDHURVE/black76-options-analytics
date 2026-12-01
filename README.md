<div align="center">

# Black-76 Options Analytics

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/pandas-2.3-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.15-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![tests](https://img.shields.io/badge/tests-81%20passing-2EA44F?logo=pytest&logoColor=white)](tests/)
[![market](https://img.shields.io/badge/market-NSE%20|%20BSE%20index%20options-B8860B)]()
[![status](https://img.shields.io/badge/status-complete-147D64)]()
[![license](https://img.shields.io/badge/license-MIT-64748B)](LICENSE)

</div>

Vectorised Black-76 implied volatility, Greeks and put-call-parity forward for
index option chains, with reliability flags for every value.

I built this to turn raw 1-minute option prices for Indian index options
(Nifty, Bank Nifty, Sensex) into a clean research dataset: a forward price,
an implied volatility and the four main Greeks for every strike and minute,
plus a flag that says when a number should not be trusted. Off-the-shelf
libraries either price on spot with a dividend yield (Black-Scholes), fail on
cheap or deep options, or give no hint that a value is noise. This package is
the small, tested core of that pipeline, cut down to work on one chain
snapshot at a time.

![True smile vs recovered implied volatility on a synthetic chain](docs/smile_true_vs_recovered.png)

## What it does

For one expiry at one moment (a "chain snapshot"):

1. **Time to expiry** `T` = minutes to 15:30 India time on expiry day / 525,600
   (calendar minutes in a year).
2. **Forward** from put-call parity, `F = K + e^(rT) (C - P)`, as the median
   over the 5 strikes with the smallest `|C - P|` (needs at least 3 usable
   strikes). No spot price, dividend yield or futures basis is needed.
3. **Implied volatility** by Black-76, solved with Newton's method plus a
   bisection safeguard, sigma limited to [0.001, 5.0], vectorised over the
   whole chain.
4. **Reliability flags** per option: stale (no trade for more than 2 minutes),
   price below Rs 1, outside the no-arbitrage bounds, last 30 minutes of expiry
   day, unstable forward, `|ln(K/F)| > 10%`, vega too small to pin the IV down.
5. **Smile**: one IV per strike from the out-of-the-money side (put below the
   forward, call above, the average at the money); gaps filled by a natural
   cubic spline in `ln(K/F)`, only between reliable strikes (never
   extrapolated).
6. **Greeks** at the smile IV, so a call and a put at the same strike share one
   sigma: delta and gamma per 1 point of the forward, vega per 1 volatility
   point, theta per calendar day.

## Results

From my own runs (the market data is licensed and not included here):

| Check | Result |
|---|---|
| Synthetic chains with known answers (forward, IV, Greeks) | recovered to numerical precision |
| Real 1-minute Nifty option data | 37M+ rows processed |
| ATM implied vol vs India VIX at 15:00, daily | correlation 0.92 |

From this repository (`python examples/demo.py`, synthetic chain with quote
noise of 0.15 points, 0.05 tick rounding and 5% stale quotes):

| Check | Result |
|---|---|
| Forward | true 24,083.40, recovered 24,083.32 (error -0.08 points) |
| IV error, reliable out-of-the-money options | RMS 0.06 vol points, max 0.24 |
| IV error, reliable in-the-money options | RMS 1.55 vol points (why the smile uses the OTM side) |
| Solver speed | 200,000 options in about 0.3 s on a laptop |
| Tests | 81 pytest cases, all offline |

The in-the-money result is the main lesson of the chart above: the same
quote noise is a much larger share of an in-the-money option's small time
value, so its implied volatility is noisy even when the formula is solved
exactly.

## Install and run

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest                   # 81 tests, about 2 seconds
python examples/demo.py            # prints a summary, writes docs/smile_true_vs_recovered.png
```

Use it in your own code (add `src` to the path or `pip install -e .`):

```python
import datetime as dt
import pandas as pd
from black76 import enrich_chain, implied_vol, all_greeks

iv = implied_vol(price=104.1, F=24_000, K=24_000, T=3 / 365, r=0.065, right="C")
greeks = all_greeks(F=24_000, K=24_200, T=3 / 365, r=0.065, sigma=0.12, right="CE")

# chain: columns strike, right ('C'/'P' or 'CE'/'PE'), price, optional minutes_since_trade
enriched, forward = enrich_chain(chain, now=pd.Timestamp("2026-06-05 11:00"),
                                 expiry=dt.date(2026, 6, 9), r=0.065)
```

## Layout

```
src/black76/
  pricing.py   Black-76 price, d1/d2, discount factor, no-arbitrage bounds
  iv.py        vectorised Newton + bisection IV solver, iv_status codes
  greeks.py    delta, gamma, vega (per vol point), theta (per calendar day)
  forward.py   forward from put-call parity (median of the closest strikes)
  smile.py     out-of-the-money smile with spline gap filling
  chain.py     enrich_chain(): one call that runs all of the above + flags
tests/         pytest: round trips, edge cases, finite differences, synthetic chains
examples/demo.py  synthetic chain end to end + chart
```

## Data notes

- Prices are assumed to be last traded prices or mid quotes in index points.
- The rate is a continuously compounded annual rate. In my own pipeline I use
  the India 3-month government yield published strictly before the trading
  day (no look-ahead), converted to continuous compounding.
- Times without a time zone are read as India time (Asia/Kolkata).
- All defaults (2-minute staleness, Rs 1 minimum price, 10% moneyness limit,
  0.10 minimum vega, 10-point forward dispersion) are in `ChainSettings` and
  can be changed.

## Limitations

- European exercise and a flat rate are assumed. Indian index options are
  European and cash-settled, so this fits; single-stock options would need
  more care.
- The model is Black-76 with one volatility per strike. It describes prices;
  it is not a volatility model and makes no forecast.
- With noisy prices, the reliability flags remove the worst values but not
  all noise. In-the-money options can pass every flag and still carry a
  large IV error (see the results). Use the out-of-the-money smile.
- Deep in-the-money options whose time value is below floating-point
  precision of the price have no recoverable IV; they return NaN.
- Discrete dividends, early exercise and intraday rate changes are not
  modelled.

## License

MIT, see [LICENSE](LICENSE).
