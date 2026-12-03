"""Step 4: fit the Hidden Markov Model to ALL the data and see what moods it finds.

!!! HINDSIGHT RESULTS !!!
This step fits on 1990-2026 at once and labels each day using past AND future
data. It shows what the model discovers, but it is NOT a fair test. The fair,
no-peeking version is Step 5 (walk-forward).

Run from the project root:  python scripts/04_hmm_explore.py
Outputs:
  reports/04_hmm_moods.png     - the three bell curves the model learned
  reports/04_hmm_hindsight.png - price coloured by the model's (hindsight) mood
  reports/04_hmm_report.txt    - parameters, transition table, comparisons
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tether import baseline  # noqa: E402
from tether import evaluate as ev  # noqa: E402
from tether.crises import CONTROLS, CRISES  # noqa: E402
from tether.data import load_prices  # noqa: E402
from tether.features import build_features  # noqa: E402
from tether.model import fit_hmm, most_likely, observations  # noqa: E402

REPORTS = ROOT / "reports"
START = "1990-02-09"  # same start as the baseline, for a like-for-like comparison
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
MOOD_COLOURS = {"calm": "#9dc8f7", "normal": "#2370cd", "stressed": "#0e3d7e"}
SHADE = {"calm": None, "normal": "#cce3fd", "stressed": "#519ced"}
CRISIS_COLOUR = "#f2c6a8"


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def plot_bell_curves(params: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    x = np.linspace(-8, 8, 800)
    for mood, p in params.iterrows():
        mu, sd = p.daily_mean * 100, p.daily_sd * 100
        y = np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        ax.plot(x, y, color=MOOD_COLOURS[mood], lw=2,
                label=f"{mood.capitalize()}: typical day ±{sd:.2f}% "
                      f"({p.annual_vol:.0%} a year)")
        ax.text(mu + sd * 1.05, y.max() * 0.62, mood.capitalize(), fontsize=9.5, color=INK)
    ax.set_xlabel("Daily move (%)", color=MUTED, fontsize=9)
    ax.set_ylabel("How often (density)", color=MUTED, fontsize=9)
    ax.set_yticks([])
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("What each mood 'looks like': the bell curve of daily moves the HMM learned",
                 loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_hindsight(f: pd.DataFrame, probs: pd.DataFrame, labels: pd.Series,
                   path: Path) -> None:
    fig, (ax1, ax_strip, ax2) = plt.subplots(
        3, 1, figsize=(12, 7.5), dpi=150, sharex=True,
        gridspec_kw={"height_ratios": [5, 0.35, 2.6]})
    for _, sp in ev.spells(labels).iterrows():
        if SHADE[sp.mood]:
            ax1.axvspan(sp.start, sp.end + pd.Timedelta(days=1), color=SHADE[sp.mood], lw=0)
    ax1.plot(f.index, f.close, color=INK, lw=1.0)
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_title("STI level (log scale), background = HMM mood  —  HINDSIGHT: "
                  "uses future data, not a fair test", loc="left", fontsize=10.5, color=INK)
    style(ax1)

    for name, s, e in CRISES:
        ax_strip.axvspan(pd.Timestamp(s), pd.Timestamp(e),
                         color=GRID if name in CONTROLS else CRISIS_COLOUR, lw=0)
    ax_strip.set_yticks([])
    ax_strip.set_ylabel("answer\nkey", rotation=0, ha="right", va="center",
                        fontsize=8, color=MUTED)
    for side in ("top", "right", "left", "bottom"):
        ax_strip.spines[side].set_visible(False)

    ax2.fill_between(probs.index, probs["stressed"] * 100, 0, color="#519ced", lw=0)
    ax2.set_ylim(0, 100)
    ax2.set_title("Model's probability that the day is 'stressed' (%)", loc="left",
                  fontsize=10.5, color=INK)
    style(ax2)
    ax2.xaxis.set_major_locator(mdates.YearLocator(4))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.set_xlim(f.index[0], f.index[-1])

    handles = [Patch(facecolor="white", edgecolor=GRID, label="Calm"),
               Patch(facecolor=SHADE["normal"], label="Normal"),
               Patch(facecolor=SHADE["stressed"], label="Stressed"),
               Patch(facecolor=CRISIS_COLOUR, label="Known crisis (answer key)"),
               Patch(facecolor=GRID, label="Control (should NOT be stressed)")]
    fig.legend(handles=handles, loc="upper left", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.005, 0.965))
    fig.suptitle("3-mood HMM on daily STI moves, 1990-2026 (hindsight fit)",
                 x=0.01, ha="left", y=0.995, fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def summary_block(name: str, labels: pd.Series, f: pd.DataFrame) -> list[str]:
    s = ev.mood_summary(labels, f.log_return)
    h = ev.headline(labels)
    sp = ev.spells(labels)
    lines = [name,
             f"  {'mood':10}{'days':>7}{'avg spell':>11}{'vol next20':>12}{'P(down>5%)':>12}"]
    for mood, r in s.iterrows():
        lines.append(f"  {mood:10}{r.share_of_days:>7.0%}{r.avg_spell_days:>9.0f} d"
                     f"{r.next20_vol:>12.0%}{r.next20_big_drop:>12.0%}")
    lines.append(f"  stressed on crisis days {h['stressed_in_crises']:.0%}, "
                 f"on other days {h['stressed_outside_crises']:.0%}, "
                 f"{h['mood_changes_per_year']:.1f} mood changes/yr, "
                 f"{(sp.days <= 2).mean():.0%} of spells last 1-2 days")
    return lines


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    f = build_features(load_prices("^STI")).loc[START:]

    hmm = fit_hmm(observations(f, "returns"), n_states=3, n_starts=20)
    probs = hmm.hindsight_probs(observations(f, "returns"), f.index)
    labels = most_likely(probs)
    params = hmm.mood_params()

    lines = ["!!! HINDSIGHT: fitted on all of 1990-2026 and labels use future data. !!!",
             "!!! Shows what the model finds, NOT how it would have done live.     !!!",
             "", "WHAT EACH MOOD LOOKS LIKE (learned by the model, not set by us)", ""]
    for mood, p in params.iterrows():
        lines.append(f"  {mood:9} typical daily move ±{p.daily_sd:.2%}  "
                     f"(= {p.annual_vol:.0%} a year), average day {p.daily_mean:+.3%}")
    lines += ["", "TRANSITION TABLE  P(tomorrow's mood | today's mood)", ""]
    lines.append(hmm.transmat.map(lambda v: f"{v:.2%}").to_string())
    lines += ["", "IN PLAIN WORDS", ""]
    for mood, p in params.iterrows():
        lines.append(f"  If {mood} today: {p.stay_prob:.1%} chance still {mood} tomorrow "
                     f"-> a {mood} spell lasts ~{p.expected_days:.0f} trading days on average")
    lines += ["", f"Log-likelihood of best fit: {hmm.log_likelihood:.1f} "
              "(best of 20 random starts)", ""]

    lines += ["COMPARISON (both judged the same way; HMM numbers are hindsight-flattered)", ""]
    lines += summary_block("BASELINE (fair, no future data)", baseline.label(
        build_features(load_prices("^STI")).vol_20d).loc[START:], f)
    lines += [""]
    lines += summary_block("HMM, returns only (HINDSIGHT)", labels, f)

    other = fit_hmm(observations(f, "returns_vol"), n_states=3, n_starts=20)
    other_lab = most_likely(other.hindsight_probs(observations(f, "returns_vol"), f.index))
    lines += [""]
    lines += summary_block("HMM, returns + 20-day vol (HINDSIGHT, candidate for Step 5)",
                           other_lab, f)
    lines += ["", f"Latest day ({f.index[-1].date()}), hindsight probabilities: "
              + ", ".join(f"{m} {probs.iloc[-1][m]:.0%}" for m in hmm.moods)]

    (REPORTS / "04_hmm_report.txt").write_text("\n".join(lines), encoding="utf-8")
    plot_bell_curves(params, REPORTS / "04_hmm_moods.png")
    plot_hindsight(f, probs, labels, REPORTS / "04_hmm_hindsight.png")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
