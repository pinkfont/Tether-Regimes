"""Running Tether Regimes day to day, exactly the way the walk-forward test did.

Two saved files carry the state between runs (both in results/):
  * model_state.json  - the current model (bell curves + stickiness table) and
                        the date it was fitted on.
  * history.csv       - every day's mood probabilities since 1993, as they
                        were (or would have been) known on that day.

Each run (`update`):
  1. If a month has finished since the last fit, refit on all data up to that
     month's last trading day (starting from last month's answer, plus fresh
     guesses), exactly as in the walk-forward test.
  2. Label every new day with the forward filter, using the model that was
     current on that day. Days already in the history are never changed.

`current_regime` then turns the history into the facts the Telegram bot and
web app show, and `summary_text` writes them in plain English.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from tether import evaluate as ev
from tether.features import TRADING_DAYS_PER_YEAR
from tether.model import (DEFAULT_STATES, DEFAULT_VARIANT, MOOD_NAMES, FittedHMM,
                          fit_hmm, most_likely, observations)
from tether.walkforward import _warm_start, forward_filter

RESULTS = Path(__file__).resolve().parents[2] / "results"
MODEL_FILE = RESULTS / "model_state.json"
HISTORY_FILE = RESULTS / "history.csv"
DISCLAIMER = "Describes the market's mood; it does not predict prices. Educational use only."


# ---------------------------------------------------------------- saving state
def save_model(hmm: FittedHMM, fit_date: pd.Timestamp, path: Path | None = None) -> None:
    path = path or MODEL_FILE
    o = hmm.order
    m = hmm.model
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({
        "fit_date": str(pd.Timestamp(fit_date).date()),
        "variant": DEFAULT_VARIANT,
        "moods": hmm.moods,
        "log_likelihood": hmm.log_likelihood,
        "startprob": m.startprob_[o].tolist(),
        "transmat": m.transmat_[np.ix_(o, o)].tolist(),
        "means": m.means_[o].tolist(),
        "covars": m.covars_[o].tolist(),
    }, indent=2), encoding="utf-8")


def load_model(path: Path | None = None) -> tuple[FittedHMM, pd.Timestamp]:
    path = path or MODEL_FILE
    s = json.loads(path.read_text(encoding="utf-8"))
    k = len(s["moods"])
    m = GaussianHMM(n_components=k, covariance_type="full", init_params="")
    m.startprob_ = np.array(s["startprob"])
    m.transmat_ = np.array(s["transmat"])
    m.means_ = np.array(s["means"])
    m.covars_ = np.array(s["covars"])
    m.n_features = m.means_.shape[1]
    hmm = FittedHMM(model=m, order=np.arange(k), moods=s["moods"],
                    log_likelihood=s["log_likelihood"])
    return hmm, pd.Timestamp(s["fit_date"])


def load_history(path: Path | None = None) -> pd.DataFrame:
    path = path or HISTORY_FILE
    return pd.read_csv(path, index_col="date", parse_dates=True)


def save_history(hist: pd.DataFrame, path: Path | None = None) -> None:
    path = path or HISTORY_FILE
    path.parent.mkdir(exist_ok=True)
    hist.to_csv(path, index_label="date", float_format="%.6f")


# ---------------------------------------------------------------- refitting
def completed_month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each month that is definitely over (a later day exists)."""
    ends = pd.Series(index, index=index).groupby(index.to_period("M")).max()
    return pd.DatetimeIndex(ends[ends < index[-1]].to_numpy())


def refit(X: np.ndarray, n_train: int, prev: FittedHMM | None, seed: int) -> FittedHMM:
    """Fit on X[:n_train]: fresh guesses + last month's answer, keep the best."""
    X_train = X[:n_train]
    hmm = fit_hmm(X_train, n_states=DEFAULT_STATES, n_starts=2, seed=seed)
    if prev is not None:
        warm = _warm_start(prev, X_train)
        ll = warm.score(X_train)
        if ll > hmm.log_likelihood:
            hmm = FittedHMM(model=warm, order=np.argsort(warm.covars_[:, 0, 0]),
                            moods=MOOD_NAMES[DEFAULT_STATES], log_likelihood=ll)
    return hmm


def update(features: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Bring history.csv and model_state.json up to the latest day in `features`.

    Returns the updated history and a list of what happened (for logs).
    """
    log: list[str] = []
    hist = load_history()
    hmm, fit_date = load_model()
    idx = features.index
    X = observations(features)
    new_days = idx[idx > hist.index[-1]]
    if len(new_days) == 0:
        return hist, ["No new trading days - nothing to do."]

    # Every completed month end after the current fit gets its own refit, so
    # each new day is labelled by the model that was current on that day.
    refit_dates = [d for d in completed_month_ends(idx) if d > fit_date]
    segments = []                      # (model, days it labels)
    remaining = new_days
    for d in refit_dates:
        before = remaining[remaining <= d]
        if len(before):
            segments.append((hmm, before))
        remaining = remaining[remaining > d]
        hmm = refit(X, idx.get_loc(d) + 1, hmm, seed=int(d.strftime("%Y%m")))
        fit_date = d
        save_model(hmm, fit_date)
        log.append(f"Refitted the model on data up to {d.date()}.")
    if len(remaining):
        segments.append((hmm, remaining))

    rows = []
    for model, days in segments:
        n_upto = idx.get_loc(days[-1]) + 1
        probs = forward_filter(X[:n_upto], model)
        rows.append(pd.DataFrame(probs[n_upto - len(days):n_upto], index=days,
                                 columns=model.moods))
    added = pd.concat(rows)
    added.index.name = "date"
    hist = pd.concat([hist, added])
    save_history(hist)
    log.append(f"Labelled {len(added)} new day(s): {added.index[0].date()} "
               f"to {added.index[-1].date()}.")
    if verbose:
        print("\n".join(log))
    return hist, log


def initialise(features: pd.DataFrame, walkforward_probs: Path, verbose: bool = True) -> None:
    """One-off: start the live state from the Step 5 walk-forward results.

    The history is copied from the walk-forward run. The model is refitted at
    the last completed month end (the model the walk-forward used for the
    current month), so tomorrow's update continues seamlessly.
    """
    probs = pd.read_csv(walkforward_probs, index_col=0, parse_dates=True)
    probs.index.name = "date"
    save_history(probs)
    idx = features.index
    last_end = completed_month_ends(idx)[-1]
    X = observations(features)
    hmm = fit_hmm(X[:idx.get_loc(last_end) + 1], n_states=DEFAULT_STATES, n_starts=10)
    save_model(hmm, last_end)
    if verbose:
        print(f"History: {len(probs)} days to {probs.index[-1].date()}; "
              f"model fitted on data up to {last_end.date()}.")


# ---------------------------------------------------------------- reporting
CONFIDENCE_WORDS = [(0.90, "very clear"), (0.70, "fairly clear"), (0.0, "mixed signals")]


def confidence_words(p: float) -> str:
    """The model's probabilities are near all-or-nothing (see Step 5), so they
    are shown as how clearly the data fits, not as true odds."""
    return next(w for cut, w in CONFIDENCE_WORDS if p >= cut)


@dataclass
class RegimeReport:
    date: pd.Timestamp
    mood: str
    probs: dict[str, float]
    clarity: str
    days_in_mood: int
    previous_mood: str              # mood on the previous trading day
    changed_today: bool
    close: float
    daily_move: float               # log return
    vol_20d: float
    vol_rank: float                 # share of all days since 1988 with lower/equal vol
    drawdown_1y: float
    mood_table: pd.DataFrame        # per mood, from the live-style history
    transitions: pd.DataFrame       # P(tomorrow | today), from the live-style history
    model_fit_date: pd.Timestamp
    notes: list[str] = field(default_factory=list)


def mood_table(labels: pd.Series, returns: pd.Series) -> pd.DataFrame:
    """Per mood: how common, how long it lasts, how bumpy, average return, and
    what the following 20 days looked like. All from live-style labels."""
    s = ev.mood_summary(labels, returns)
    lab = labels.dropna()
    r = returns.reindex(lab.index)
    s["avg_return_ann"] = [r[lab == m].mean() * TRADING_DAYS_PER_YEAR for m in s.index]
    return s


def empirical_transitions(labels: pd.Series) -> pd.DataFrame:
    """How often each mood was followed by each mood the next trading day."""
    lab = labels.dropna()
    t = pd.crosstab(lab.iloc[:-1].to_numpy(), lab.iloc[1:].to_numpy(), normalize="index")
    order = [m for m in ev.MOOD_ORDER if m in t.index]
    return t.reindex(index=order, columns=order, fill_value=0.0)


def current_regime(features: pd.DataFrame, hist: pd.DataFrame | None = None) -> RegimeReport:
    hist = load_history() if hist is None else hist
    _, fit_date = load_model()
    labels = most_likely(hist)
    day = hist.index[-1]
    sp = ev.spells(labels)
    last = features.loc[day]
    notes = []
    if features.index[-1] > day:
        notes.append("Price data is newer than the mood history - run update().")
    return RegimeReport(
        date=day,
        mood=labels.iloc[-1],
        probs=hist.iloc[-1].to_dict(),
        clarity=confidence_words(hist.iloc[-1].max()),
        days_in_mood=int(sp.days.iloc[-1]),
        previous_mood=labels.iloc[-2],
        changed_today=labels.iloc[-1] != labels.iloc[-2],
        close=float(last.close),
        daily_move=float(last.log_return),
        vol_20d=float(last.vol_20d),
        vol_rank=float((features.vol_20d.loc[:day] <= last.vol_20d).mean()),
        drawdown_1y=float(last.drawdown_1y),
        mood_table=mood_table(labels, features.log_return),
        transitions=empirical_transitions(labels),
        model_fit_date=fit_date,
        notes=notes,
    )


def summary_text(r: RegimeReport, market: str = "STI") -> str:
    """The plain-English daily summary (used by Telegram and the web app)."""
    row = r.mood_table.loc[r.mood]
    stay = r.transitions.loc[r.mood, r.mood]
    others = [f"{p:.1%} {m}" for m, p in r.transitions.loc[r.mood].items()
              if m != r.mood and p >= 0.0005]
    lines = [f"Tether Regimes - {market} - {r.date:%a %d %b %Y}", ""]
    if r.changed_today:
        lines.append(f"MOOD CHANGE: {r.previous_mood.upper()} -> {r.mood.upper()}")
    lines += [
        f"Mood: {r.mood.upper()} ({r.clarity}, {r.probs[r.mood]:.0%})",
        f"In this mood for {r.days_in_mood} trading day{'s' if r.days_in_mood != 1 else ''}"
        f" (it usually lasts ~{row.avg_spell_days:.0f}).",
        "",
        f"{market} {r.close:,.2f} ({np.expm1(r.daily_move):+.2%} today), "
        f"{-r.drawdown_1y:.1%} below its 1-year high." if r.drawdown_1y < -0.0005 else
        f"{market} {r.close:,.2f} ({np.expm1(r.daily_move):+.2%} today), at its 1-year high.",
        f"Bumpiness: {r.vol_20d:.1%} a year - higher than {r.vol_rank:.0%} of days since 1988.",
        "",
        f"After a {r.mood} day: {stay:.1%} chance still {r.mood} tomorrow"
        + (f" ({', '.join(others)})." if others else "."),
        f"In past {r.mood} spells, the next 20 days were {row.next20_vol:.0%}-a-year bumpy "
        f"and ended >5% lower {row.next20_big_drop:.0%} of the time.",
        "",
        DISCLAIMER,
    ]
    return "\n".join(lines + r.notes)
