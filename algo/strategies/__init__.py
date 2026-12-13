"""
A strategy turns the price history up to and including day t into target weights.

The engine slices the history before calling, so a strategy cannot see day t+1.
Weights are fractions of portfolio value; whatever they don't add up to stays in cash.
"""

from __future__ import annotations

from typing import Protocol

import pandas as pd


class Strategy(Protocol):
    name: str
    lookback: int   # trading days of history needed before the first decision

    def target_weights(self, history: pd.DataFrame, current: pd.Series) -> pd.Series: ...


from .basic import BuyAndHold, EqualWeight  # noqa: E402
from .black_litterman import BlackLitterman  # noqa: E402
from .max_sharpe import MaxSharpe  # noqa: E402
from .min_variance import MinVariance  # noqa: E402
from .risk_parity import RiskParity  # noqa: E402
from .valuation_band import ValuationBand  # noqa: E402  (needs signals, so not in REGISTRY)

REGISTRY = {"equal_weight": EqualWeight, "buy_and_hold": BuyAndHold, "min_variance": MinVariance, "max_sharpe": MaxSharpe, "risk_parity": RiskParity,
            "black_litterman": BlackLitterman}

__all__ = ["Strategy", "EqualWeight", "BuyAndHold", "MinVariance", "MaxSharpe", "RiskParity", "BlackLitterman", "ValuationBand", "REGISTRY"]
