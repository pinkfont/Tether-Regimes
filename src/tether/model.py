"""The Hidden Markov Model (HMM): the market's mood is hidden, we only see
its behaviour, and the model works out the moods from that behaviour.

Three ingredients the model learns from the data by itself:
  1. Emissions   - what each mood 'looks like': a bell curve of daily returns
                   with its own average (mean) and spread (volatility).
  2. Transitions - how sticky each mood is: a table of
                   P(tomorrow's mood | today's mood).
  3. Start probs - which mood the first day was likely in (minor detail).

hmmlearn numbers its states 0, 1, 2 in a random order each fit, so after
fitting we always sort them by volatility: calmest first, wildest last. That
way 'stressed' means the same thing after every fit (no 'label switching').
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from tether.features import TRADING_DAYS_PER_YEAR

# hmmlearn logs a harmless "not converging" note when an update improves the
# fit by less than rounding error; keep the output readable.
logging.getLogger("hmmlearn").setLevel(logging.ERROR)

MOOD_NAMES = {
    2: ["calm", "stressed"],
    3: ["calm", "normal", "stressed"],
    4: ["calm", "normal", "elevated", "stressed"],
    # 5 and 6 are only used for the Step 6 BIC comparison
    5: ["calm", "normal", "elevated", "high", "stressed"],
    6: ["calm", "quiet", "normal", "elevated", "high", "stressed"],
}

# Which readings the model sees each day.
# Chosen in Step 5 (walk-forward test): "returns_vol" caught more crisis days
# (71% vs 63% for the baseline), flagged COVID in 6 days vs 12 and flickered
# about a third less. "returns" only looked good in hindsight and flickered
# 22 times a year when run honestly, so it is kept only for comparison.
DEFAULT_VARIANT = "returns_vol"
DEFAULT_STATES = 3

VARIANTS = {
    # The textbook HMM: just the daily move. The model's 'stickiness' does the
    # smoothing that the 20-day window does for the baseline.
    "returns": ["log_return"],
    # Daily move plus the (log of) 20-day volatility.
    "returns_vol": ["log_return", "log_vol_20d"],
}


def observations(features: pd.DataFrame, variant: str = DEFAULT_VARIANT) -> np.ndarray:
    """Build the number matrix the HMM sees. Returns are in % for stability."""
    cols = {
        "log_return": features["log_return"] * 100,
        "log_vol_20d": np.log(features["vol_20d"]),
    }
    return np.column_stack([cols[c].to_numpy() for c in VARIANTS[variant]])


@dataclass
class FittedHMM:
    model: GaussianHMM
    order: np.ndarray          # order[k] = hmmlearn state index of the k-th calmest mood
    moods: list[str]
    log_likelihood: float

    # ---- parameters, re-ordered calmest -> wildest -------------------------
    @property
    def transmat(self) -> pd.DataFrame:
        t = self.model.transmat_[np.ix_(self.order, self.order)]
        return pd.DataFrame(t, index=self.moods, columns=self.moods)

    @property
    def startprob(self) -> np.ndarray:
        return self.model.startprob_[self.order]

    def mood_params(self) -> pd.DataFrame:
        """Average daily return and annualised volatility of each mood's bell curve."""
        means = self.model.means_[self.order, 0] / 100
        sd = np.sqrt(self.model.covars_[self.order, 0, 0]) / 100
        trans = self.transmat.to_numpy()
        return pd.DataFrame({
            "daily_mean": means,
            "daily_sd": sd,
            "annual_vol": sd * np.sqrt(TRADING_DAYS_PER_YEAR),
            "stay_prob": np.diag(trans),
            "expected_days": 1 / (1 - np.diag(trans)),
        }, index=self.moods)

    # ---- per-day probabilities ---------------------------------------------
    def hindsight_probs(self, X: np.ndarray, index: pd.Index) -> pd.DataFrame:
        """P(mood on day t | ALL days, past AND future).

        WARNING: uses the future. Fine for exploring what the model found;
        never valid as a 'what we'd have known on the day' result.
        """
        p = self.model.predict_proba(X)[:, self.order]
        return pd.DataFrame(p, index=index, columns=self.moods)


def fit_hmm(X: np.ndarray, n_states: int = DEFAULT_STATES, n_starts: int = 10,
            seed: int = 0) -> FittedHMM:
    """Fit from several random starting guesses and keep the best one.

    The fitting method (Baum-Welch) only climbs to the nearest hilltop, so a
    single unlucky start can get stuck on a poor answer. Several starts, keep
    the highest log-likelihood (= the parameters that best explain the data).
    """
    best = None
    for i in range(n_starts):
        m = GaussianHMM(n_components=n_states, covariance_type="full",
                        n_iter=500, tol=1e-4, random_state=seed + i)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X)
        ll = m.score(X)
        if best is None or ll > best[0]:
            best = (ll, m)
    ll, m = best
    order = np.argsort(m.covars_[:, 0, 0])   # sort by spread of daily returns
    return FittedHMM(model=m, order=order, moods=MOOD_NAMES[n_states],
                     log_likelihood=ll)


def n_parameters(n_states: int, n_features: int) -> int:
    """How many numbers a full-covariance Gaussian HMM has to learn."""
    k, d = n_states, n_features
    start = k - 1                     # starting mood probabilities (sum to 1)
    trans = k * (k - 1)               # each row of the transition table sums to 1
    means = k * d                     # centre of each mood's bell curve
    covs = k * d * (d + 1) // 2       # spread (and tilt) of each bell curve
    return start + trans + means + covs


def bic(hmm: FittedHMM, X: np.ndarray) -> float:
    """Bayesian Information Criterion: lower is better.

    BIC = -2 x log-likelihood + (number of parameters) x ln(number of days)
    The first part rewards fitting the data; the second part charges a fee
    for every extra number the model needs, so extra moods must earn their keep.
    """
    k = len(hmm.moods)
    return -2 * hmm.log_likelihood + n_parameters(k, X.shape[1]) * np.log(len(X))


def most_likely(probs: pd.DataFrame) -> pd.Series:
    """Turn per-mood probabilities into one label per day."""
    lab = probs.idxmax(axis=1)
    lab.name = "mood"
    return lab
