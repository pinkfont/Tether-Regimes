"""The 'dumb baseline': label moods with two volatility cut-offs.

Rule (fixed in advance, NOT tuned after seeing results):
  * stressed  if today's 20-day volatility is above the 80th percentile
              of every 20-day volatility seen BEFORE today
  * calm      if it is below the 33rd percentile of that history
  * normal    otherwise

Using only past days to set the cut-offs means the rule could have been run
live on any date. The first ~2 years have no label (not enough history).
"""

from __future__ import annotations

import pandas as pd

CALM_PCT = 0.33
STRESS_PCT = 0.80
MIN_HISTORY = 504  # ~2 years of trading days before the first label

MOODS = ["calm", "normal", "stressed"]


def thresholds(vol: pd.Series) -> pd.DataFrame:
    """Calm and stressed cut-offs for each date, from history before that date."""
    past = vol.shift(1).expanding(min_periods=MIN_HISTORY)
    return pd.DataFrame({"calm_below": past.quantile(CALM_PCT),
                         "stressed_above": past.quantile(STRESS_PCT)})


def label(vol: pd.Series) -> pd.Series:
    """One mood per day: 'calm', 'normal' or 'stressed' (NaN during warm-up)."""
    th = thresholds(vol)
    out = pd.Series("normal", index=vol.index, dtype=object)
    out[vol < th["calm_below"]] = "calm"
    out[vol > th["stressed_above"]] = "stressed"
    out[th["stressed_above"].isna()] = None
    out.name = "mood"
    return out
