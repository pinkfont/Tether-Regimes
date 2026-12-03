"""Turning daily prices into the three 'readings' the model will look at.

Every reading here uses ONLY today's and earlier prices. Nothing peeks at
tomorrow, so a reading for any date could have been computed on that date.

1. Log return       - how much the market moved today.
2. Rolling volatility - how bumpy the last ~month (20 trading days) has been.
3. Drawdown         - how far the market is below its highest point of the
                      past year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
VOL_WINDOW = 20         # ~1 month of trading days
DRAWDOWN_WINDOW = 252   # ~1 year of trading days


def log_returns(prices: pd.Series) -> pd.Series:
    """r_t = ln(P_t / P_{t-1}).  ~= today's % change for normal-sized moves."""
    return np.log(prices / prices.shift(1))


def rolling_volatility(returns: pd.Series, window: int = VOL_WINDOW,
                       annualise: bool = True) -> pd.Series:
    """Standard deviation of the last `window` daily returns.

    Annualised by multiplying by sqrt(252) so it reads as a yearly % figure,
    the convention used everywhere in finance (e.g. "vol is 15%").
    """
    vol = returns.rolling(window, min_periods=window).std()
    return vol * np.sqrt(TRADING_DAYS_PER_YEAR) if annualise else vol


def drawdown(prices: pd.Series, window: int = DRAWDOWN_WINDOW) -> pd.Series:
    """Today's price vs the highest close in the past `window` days (incl. today).

    0 means "at a 1-year high"; -0.20 means "20% below the 1-year high".
    A 1-year peak is used instead of the all-time peak, because the STI spent
    2008-2020 below its 2007 high and an all-time measure would call that
    whole decade a 'crisis'.
    """
    peak = prices.rolling(window, min_periods=1).max()
    return prices / peak - 1


def build_features(prices: pd.Series) -> pd.DataFrame:
    """All three readings side by side, with warm-up rows dropped."""
    r = log_returns(prices)
    df = pd.DataFrame({
        "close": prices,
        "log_return": r,
        "vol_20d": rolling_volatility(r),
        "drawdown_1y": drawdown(prices),
    })
    return df.dropna()
