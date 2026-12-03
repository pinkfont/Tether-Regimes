"""Checks for the from-scratch HMM in src/tether/hmm.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tether.hmm import GaussianHMM  # noqa: E402


def two_mood_data(n: int = 3000, seed: int = 0):
    """Made-up data that really does switch between a calm and a wild mood."""
    rng = np.random.default_rng(seed)
    A = np.array([[0.98, 0.02], [0.05, 0.95]])
    state = np.empty(n, dtype=int)
    state[0] = 0
    for t in range(1, n):
        state[t] = rng.choice(2, p=A[state[t - 1]])
    sd = np.where(state == 0, 0.5, 2.0)
    return rng.normal(0, sd)[:, None], state, A


def test_recovers_known_moods():
    X, state, A = two_mood_data()
    m = GaussianHMM(2, random_state=0).fit(X)
    order = np.argsort(m.covars_[:, 0, 0])
    sds = np.sqrt(m.covars_[order, 0, 0])
    assert sds == pytest.approx([0.5, 2.0], rel=0.1)
    assert m.transmat_[np.ix_(order, order)] == pytest.approx(A, abs=0.03)
    guessed = np.argsort(order)[m.predict_proba(X).argmax(1)]
    assert (guessed == state).mean() > 0.9


def test_each_round_never_lowers_the_fit():
    X, _, _ = two_mood_data(800, seed=3)
    m = GaussianHMM(2, random_state=1, n_iter=1)
    m.fit(X)
    scores = [m.score(X)]
    m.init_params = ""
    for _ in range(15):
        m.fit(X)
        scores.append(m.score(X))
    assert np.all(np.diff(scores) > -1e-6)


def test_matches_hmmlearn_exactly():
    """Same parameters -> same likelihood and probabilities; one learning step
    -> same new parameters. Skipped where hmmlearn isn't installed."""
    hl = pytest.importorskip("hmmlearn.hmm")
    X, _, _ = two_mood_data(1500, seed=5)
    X = np.column_stack([X[:, 0], np.abs(X[:, 0]) + np.random.default_rng(9).normal(0, .1, len(X))])
    start = hl.GaussianHMM(3, "full", n_iter=3, random_state=2).fit(X)

    def copy(src, dst):
        for name in ("startprob_", "transmat_", "means_", "covars_"):
            setattr(dst, name, getattr(src, name).copy())

    ours = GaussianHMM(3, init_params="")
    copy(start, ours)
    assert ours.score(X) == pytest.approx(start.score(X), abs=1e-6)
    np.testing.assert_allclose(ours.predict_proba(X), start.predict_proba(X), atol=1e-9)

    a = hl.GaussianHMM(3, "full", n_iter=1, init_params="", tol=0)
    b = GaussianHMM(3, n_iter=1, init_params="", tol=0)
    copy(start, a)
    copy(start, b)
    a.fit(X)
    b.fit(X)
    for name in ("startprob_", "transmat_", "means_", "covars_"):
        np.testing.assert_allclose(getattr(b, name), getattr(a, name), atol=1e-8)
