"""Scoring any set of mood labels, so the baseline and the HMM are judged
by exactly the same tests.

Two kinds of check:
  * History check - does 'stressed' line up with the answer-key crises, and how
    late does it notice them?
  * Usefulness check - does today's label say anything about the NEXT 20 days?
    This is the one that matters for a live tool: a label is only useful if it
    tells you something you didn't already know.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tether.crises import ANSWER_KEYS, crisis_mask
from tether.features import TRADING_DAYS_PER_YEAR

MOOD_ORDER = ["calm", "quiet", "normal", "elevated", "high", "stressed"]  # calmest -> wildest
HORIZON = 20  # trading days ahead for the usefulness check
BIG_DROP = np.log(0.95)  # "ended the next 20 days more than 5% lower"


def spells(labels: pd.Series) -> pd.DataFrame:
    """Unbroken runs of the same label: mood, start, end, length in days."""
    lab = labels.dropna()
    run_id = (lab != lab.shift()).cumsum()
    g = lab.groupby(run_id)
    return pd.DataFrame({"mood": g.first(),
                         "start": g.apply(lambda s: s.index[0]),
                         "end": g.apply(lambda s: s.index[-1]),
                         "days": g.size()}).reset_index(drop=True)


def mood_summary(labels: pd.Series, returns: pd.Series) -> pd.DataFrame:
    """Per mood: share of days, typical spell length, and what happened NEXT."""
    lab = labels.dropna()
    r = returns.reindex(lab.index)
    fwd_vol = (returns.rolling(HORIZON).std().shift(-HORIZON)
               * np.sqrt(TRADING_DAYS_PER_YEAR)).reindex(lab.index)
    fwd_ret = returns.rolling(HORIZON).sum().shift(-HORIZON).reindex(lab.index)
    sp = spells(lab)
    rows = []
    for mood in [m for m in MOOD_ORDER if m in set(lab)]:
        m = lab == mood
        rows.append({
            "mood": mood,
            "share_of_days": m.mean(),
            "avg_spell_days": sp.loc[sp.mood == mood, "days"].mean(),
            "same_day_vol": r[m].std() * np.sqrt(TRADING_DAYS_PER_YEAR),
            "next20_vol": fwd_vol[m].median(),
            "next20_return": fwd_ret[m].median(),
            "next20_big_drop": (fwd_ret[m] < BIG_DROP).mean(),
        })
    return pd.DataFrame(rows).set_index("mood")


def crisis_detection(labels: pd.Series, market: str = "^STI") -> pd.DataFrame:
    """For each answer-key window: share of days called stressed, and delay.

    For the control window (2022) a LOW stressed share is the good result.
    """
    crises, controls = ANSWER_KEYS[market]
    rows = []
    for name, start, end in crises:
        window = labels[(labels.index >= start) & (labels.index <= end)].dropna()
        if window.empty:
            rows.append({"crisis": name, "stressed_share": np.nan,
                         "days_to_detect": "no label yet", "control": name in controls})
            continue
        hit = window == "stressed"
        if hit.any():
            delay = int(np.argmax(hit.to_numpy()))
        else:
            delay = "none (correct)" if name in controls else "missed"
        rows.append({"crisis": name, "stressed_share": hit.mean(),
                     "days_to_detect": delay, "control": name in controls})
    return pd.DataFrame(rows)


def headline(labels: pd.Series, market: str = "^STI") -> dict:
    """A few single numbers for quick comparison between models."""
    lab = labels.dropna()
    in_crisis = crisis_mask(lab.index, market=market)
    stressed = lab == "stressed"
    years = (lab.index[-1] - lab.index[0]).days / 365.25
    return {
        "stressed_in_crises": stressed[in_crisis].mean(),
        "stressed_outside_crises": stressed[~in_crisis].mean(),
        "mood_changes_per_year": (lab != lab.shift()).iloc[1:].sum() / years,
    }


def risk_score(probs: pd.DataFrame, fits: pd.DataFrame) -> pd.Series:
    """Expected volatility on each day = sum over moods of P(mood) x that mood's
    volatility, using the most recent monthly refit (known on the day).

    A fit made at the close of day D is first used on the day AFTER D, so each
    day takes the latest fit dated strictly before it.
    """
    vols = fits.set_index(pd.to_datetime(fits["fit_date"]))[
        [f"{m}_vol" for m in probs.columns]]
    vols.index = vols.index + pd.Timedelta(hours=1)
    vols = vols.reindex(probs.index, method="ffill")
    return pd.Series((probs.to_numpy() * vols.to_numpy()).sum(axis=1), index=probs.index)


def future_vol(returns: pd.Series) -> pd.Series:
    """Volatility of the NEXT 20 trading days (annualised) - the thing to predict."""
    return returns.rolling(HORIZON).std().shift(-HORIZON) * np.sqrt(TRADING_DAYS_PER_YEAR)


def rank_corr(score: pd.Series, fut: pd.Series) -> float:
    """Spearman rank correlation: 1 = perfectly ranks which months will be
    bumpiest, 0 = no better than random."""
    both = score.rename("score").to_frame().join(fut.rename("fut"), how="inner").dropna()
    return both["score"].rank().corr(both["fut"].rank())
