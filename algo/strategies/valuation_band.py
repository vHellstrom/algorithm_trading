"""
Valuation band: own a stock while it has been cheap against its own history, until
it gets rich. Signals come from `algo.valuation.hold_states` (built from prices and
EPS known on each day); this class only turns them into target weights.

Each stock has a fixed sleeve of 1/N of the portfolio. A stock that is "in" gets its
full sleeve, one that is "out" gets `core` times its sleeve (0 = sell everything,
0.25 = keep a quarter as a core holding). The rest of the sleeve sits in cash.

Between signal changes the strategy returns the current weights, so winners are not
trimmed back to their sleeve every day; when any stock changes state, every sleeve is
reset. That is closer to how you'd run it by hand than a daily 1/N reset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class ValuationBand:
    states: pd.DataFrame          # bool, index = trading days, columns = tickers (True = in)
    core: float = 0.0
    lookback: int = 1
    name: str = "valuation_band"
    _last: pd.Series | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if not 0.0 <= self.core <= 1.0:
            raise ValueError("core must be between 0 and 1.")

    def target_weights(self, history: pd.DataFrame, current: pd.Series) -> pd.Series:
        day = history.index[-1]
        state = self.states.reindex(columns=history.columns).loc[:day].iloc[-1].fillna(False).astype(bool)
        unchanged = self._last is not None and state.equals(self._last.reindex(state.index).fillna(False).astype(bool))
        self._last = state
        if unchanged:
            return current
        sleeve = 1.0 / self.states.shape[1]
        return state.map({True: sleeve, False: sleeve * self.core}).astype(float)
