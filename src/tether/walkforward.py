"""The honest test: refit every month on past data only, and label each day
using only that day and earlier days.

Two rules make this fair:
  1. Walk-forward refits. The model used during month M was fitted ONLY on
     data up to the last day of month M-1. It never saw month M while learning.
  2. Filtered (not smoothed) probabilities. The mood for day t is worked out
     from days 1..t only, one day at a time, the way a live tool would.

The forward filter, in plain words, each day:
  a) PREDICT: push yesterday's mood beliefs through the stickiness table
     ("if 90% calm yesterday, and calm stays calm 98.5% of the time ...").
  b) UPDATE:  multiply by how believable today's move is in each mood, then
     rescale so the three numbers add up to 100%. (This is Bayes' rule.)
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from tether.model import MOOD_NAMES, FittedHMM, fit_hmm


def log_gaussian(X: np.ndarray, means: np.ndarray, covars: np.ndarray) -> np.ndarray:
    """log f(x_t | mood k) for every day t and mood k (multivariate normal)."""
    n, d = X.shape
    out = np.empty((n, len(means)))
    for k, (mu, cov) in enumerate(zip(means, covars)):
        diff = X - mu
        inv = np.linalg.inv(cov)
        _, logdet = np.linalg.slogdet(cov)
        out[:, k] = -0.5 * (np.einsum("ij,jk,ik->i", diff, inv, diff)
                            + logdet + d * np.log(2 * np.pi))
    return out


def forward_filter(X: np.ndarray, hmm: FittedHMM) -> np.ndarray:
    """P(mood on day t | days 1..t), moods ordered calmest -> wildest."""
    o = hmm.order
    means, covars = hmm.model.means_[o], hmm.model.covars_[o]
    A = hmm.transmat.to_numpy()
    log_b = log_gaussian(X, means, covars)
    probs = np.empty_like(log_b)
    belief = hmm.startprob
    for t in range(len(X)):
        prior = belief @ A if t else belief               # (a) predict
        log_post = np.log(prior + 1e-300) + log_b[t]       # (b) update ...
        log_post -= log_post.max()
        post = np.exp(log_post)
        belief = post / post.sum()                         # ... and rescale
        probs[t] = belief
    return probs


def _warm_start(prev: FittedHMM, X: np.ndarray) -> GaussianHMM:
    """Refit starting from last month's answer (fast, and keeps moods stable)."""
    o = prev.order
    m = GaussianHMM(n_components=len(o), covariance_type="full", n_iter=500,
                    tol=1e-4, init_params="")
    m.startprob_ = prev.model.startprob_[o]
    m.transmat_ = prev.model.transmat_[np.ix_(o, o)]
    m.means_ = prev.model.means_[o]
    m.covars_ = prev.model.covars_[o]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X)
    return m


def walk_forward(X: np.ndarray, index: pd.DatetimeIndex, first_fit: str,
                 n_states: int = 3, fresh_starts: int = 2, seed: int = 0,
                 verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly expanding-window refits + forward filtering.

    Returns
      probs: filtered mood probabilities for every day after `first_fit`
      fits:  one row per refit (date, log-likelihood, each mood's volatility)
    """
    moods = MOOD_NAMES[n_states]
    month_ends = (pd.Series(index, index=index).groupby(index.to_period("M")).max())
    month_ends = month_ends[month_ends >= pd.Timestamp(first_fit)]
    probs = pd.DataFrame(np.nan, index=index, columns=moods)
    fit_rows, prev = [], None
    t0 = time.time()
    for i, fit_date in enumerate(month_ends):
        n_train = index.get_loc(fit_date) + 1
        X_train = X[:n_train]
        # candidates: last month's answer as a starting point + a few fresh guesses
        hmm = fit_hmm(X_train, n_states=n_states, n_starts=fresh_starts, seed=seed + i)
        if prev is not None:
            warm = _warm_start(prev, X_train)
            ll = warm.score(X_train)
            if ll > hmm.log_likelihood:
                order = np.argsort(warm.covars_[:, 0, 0])
                hmm = FittedHMM(model=warm, order=order, moods=moods, log_likelihood=ll)
        prev = hmm
        # label the NEXT month's days with this model, filtering from day 1
        next_end = month_ends.iloc[i + 1] if i + 1 < len(month_ends) else index[-1]
        n_upto = index.get_loc(next_end) + 1
        filt = forward_filter(X[:n_upto], hmm)
        probs.iloc[n_train:n_upto] = filt[n_train:n_upto]
        p = hmm.mood_params()
        fit_rows.append({"fit_date": fit_date, "log_likelihood": hmm.log_likelihood,
                         **{f"{m}_vol": p.loc[m, "annual_vol"] for m in moods},
                         **{f"{m}_stay": p.loc[m, "stay_prob"] for m in moods}})
        if verbose and (i % 60 == 0 or i == len(month_ends) - 1):
            print(f"  refit {i + 1}/{len(month_ends)} at {fit_date.date()} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return probs.dropna(), pd.DataFrame(fit_rows)
