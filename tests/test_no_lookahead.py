"""The most important property of Tether Regimes: nothing peeks at the future.

Each test computes something on data up to day N, then again with extra later
days added, and checks the answer for days up to N did not change.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tether import baseline, live  # noqa: E402
from tether import evaluate as ev  # noqa: E402
from tether.features import build_features  # noqa: E402
from tether.model import fit_hmm, observations  # noqa: E402
from tether.walkforward import forward_filter  # noqa: E402


def fake_prices(n: int = 1500, seed: int = 1) -> pd.Series:
    """A made-up price series with a calm stretch, a stormy stretch, then calm."""
    rng = np.random.default_rng(seed)
    vol = np.r_[np.full(n // 3, 0.006), np.full(n // 3, 0.025), np.full(n - 2 * (n // 3), 0.008)]
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.Series(1000 * np.exp(np.cumsum(rng.normal(0, vol))), index=idx, name="FAKE")


@pytest.fixture(scope="module")
def prices() -> pd.Series:
    return fake_prices()


@pytest.fixture(scope="module")
def hmm(prices):
    return fit_hmm(observations(build_features(prices)), n_states=3, n_starts=2)


def test_features_do_not_use_future(prices):
    full = build_features(prices)
    cut = build_features(prices.iloc[:1000])
    pd.testing.assert_frame_equal(full.loc[cut.index], cut)


def test_baseline_labels_do_not_use_future(prices):
    vol = build_features(prices).vol_20d
    full, cut = baseline.label(vol), baseline.label(vol.iloc[:1000])
    pd.testing.assert_series_equal(full.loc[cut.index], cut)


def test_forward_filter_does_not_use_future(prices, hmm):
    X = observations(build_features(prices))
    full, cut = forward_filter(X, hmm), forward_filter(X[:900], hmm)
    np.testing.assert_allclose(full[:900], cut, atol=1e-12)


def test_forward_filter_last_day_matches_hmmlearn(prices, hmm):
    """On the final day there is no future, so filtered = hmmlearn's smoothed."""
    X = observations(build_features(prices))
    ours = forward_filter(X, hmm)[-1]
    theirs = hmm.model.predict_proba(X)[-1, hmm.order]
    np.testing.assert_allclose(ours, theirs, atol=1e-8)


def test_moods_sorted_calmest_first(hmm):
    vols = hmm.mood_params().annual_vol.to_numpy()
    assert np.all(np.diff(vols) > 0)
    assert hmm.moods == ["calm", "normal", "stressed"]


def test_future_vol_uses_next_20_days_only():
    r = pd.Series(np.arange(60, dtype=float))
    fut = ev.future_vol(r)
    expected = r.iloc[11:31].std() * np.sqrt(252)   # day 10 -> days 11..30
    assert fut.iloc[10] == pytest.approx(expected)
    assert fut.iloc[-20:].isna().all()


def test_completed_month_ends_skip_current_month():
    idx = pd.bdate_range("2024-01-02", "2024-03-13")
    ends = live.completed_month_ends(idx)
    assert list(ends.strftime("%Y-%m-%d")) == ["2024-01-31", "2024-02-29"]


def test_live_update_never_rewrites_history(prices, tmp_path, monkeypatch):
    """Updating day by day must give the same answers as updating in one go,
    and must never change days already in the history."""
    monkeypatch.setattr(live, "MODEL_FILE", tmp_path / "model.json")
    monkeypatch.setattr(live, "HISTORY_FILE", tmp_path / "history.csv")
    f = build_features(prices)
    start = f.index.get_loc(pd.Timestamp("2004-06-30"))  # a month end
    X = observations(f)
    model = fit_hmm(X[:start + 1], n_states=3, n_starts=2)
    seed_hist = pd.DataFrame(forward_filter(X[:start + 1], model)[-5:],
                             index=f.index[start - 4:start + 1], columns=model.moods)

    def fresh_state():
        live.save_model(model, f.index[start])
        live.save_history(seed_hist)

    fresh_state()
    one_go, _ = live.update(f.iloc[:start + 80], verbose=False)
    fresh_state()
    for n in range(start + 2, start + 81, 13):
        step, _ = live.update(f.iloc[:n], verbose=False)
    step, _ = live.update(f.iloc[:start + 80], verbose=False)
    pd.testing.assert_frame_equal(one_go, step, check_freq=False, atol=1e-6)
    pd.testing.assert_frame_equal(step.iloc[:5], seed_hist, check_freq=False, check_names=False,
                                  atol=1e-6)


def test_summary_text_smoke(prices, tmp_path, monkeypatch):
    """The plain-English summary builds and mentions the key facts."""
    monkeypatch.setattr(live, "MODEL_FILE", tmp_path / "model.json")
    monkeypatch.setattr(live, "HISTORY_FILE", tmp_path / "history.csv")
    f = build_features(prices)
    X = observations(f)
    end = f.index.get_loc(pd.Timestamp("2004-06-30"))
    model = fit_hmm(X[:end + 1], n_states=3, n_starts=2)
    live.save_model(model, f.index[end])
    live.save_history(pd.DataFrame(forward_filter(X, model), index=f.index,
                                   columns=model.moods))
    report = live.current_regime(f)
    text = live.summary_text(report, market="FAKE")
    assert report.mood in {"calm", "normal", "stressed"}
    assert "Mood:" in text and "Bumpiness:" in text and "does not predict" in text


def test_unfinished_today_is_dropped():
    """Yahoo's 'today' row is a live price until the market closes."""
    from tether.data import drop_unfinished_today
    df = pd.DataFrame({"date": ["2026-12-02", "2026-12-03"], "close": [1.0, 2.0]})
    during = pd.Timestamp("2026-12-03 07:46", tz="UTC")   # 15:46 in Singapore
    after = pd.Timestamp("2026-12-03 10:00", tz="UTC")    # 18:00 in Singapore
    assert len(drop_unfinished_today(df, "^STI", during)) == 1
    assert len(drop_unfinished_today(df, "^STI", after)) == 2
