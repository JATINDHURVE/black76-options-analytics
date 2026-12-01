"""Black-76 option analytics: prices, implied volatility, Greeks, parity forward, smile."""
from .chain import ChainSettings, enrich_chain, time_to_expiry
from .forward import ForwardEstimate, parity_forward
from .greeks import all_greeks, delta, gamma, theta, vega
from .iv import implied_vol, iv_status
from .pricing import black76_price, d1_d2, discount, no_arbitrage_bounds, to_is_call
from .smile import otm_smile

__all__ = [
    "ChainSettings", "enrich_chain", "time_to_expiry",
    "ForwardEstimate", "parity_forward",
    "all_greeks", "delta", "gamma", "theta", "vega",
    "implied_vol", "iv_status",
    "black76_price", "d1_d2", "discount", "no_arbitrage_bounds", "to_is_call",
    "otm_smile",
]
__version__ = "0.1.0"
