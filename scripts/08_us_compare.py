"""Step 8: run the SAME method, untouched, on the US market (S&P 500), then
compare the two markets' moods.

Three questions:
  1. Does the method work on a market it was never designed on? (Same inputs,
     3 moods, monthly walk-forward - nothing re-tuned.)
  2. How do the two markets' moods compare?
  3. Do storms spread from the US to Singapore, and who goes first?

Time zones: the US trades while Singapore sleeps. A US close on day D is only
known in Singapore on day D+1, so "the US went first" is measured against the
STI's next trading day.

Run from the project root:
  python scripts/08_us_compare.py          # compute (~8 min) + report
  python scripts/08_us_compare.py --report # report only
Outputs:
  results/08_probs_gspc.csv, results/08_fits_gspc.csv
  reports/08_sti_vs_us.png, reports/08_who_goes_first.png, reports/08_report.txt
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
from tether import evaluate as ev  # noqa: E402
from tether.data import load_prices  # noqa: E402
from tether.features import build_features  # noqa: E402
from tether.model import DEFAULT_VARIANT, most_likely, observations  # noqa: E402
from tether.walkforward import walk_forward  # noqa: E402

REPORTS, RESULTS = ROOT / "reports", ROOT / "results"
SAME_START = "1988-01-01"   # give the US the same history window as the STI
FIRST_FIT, SCORE_FROM = "1992-12-31", "1993-01-01"
MIN_EPISODE = 5             # stress episodes shorter than this are treated as flicker
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
SHADE = {"calm": None, "normal": "#cce3fd", "stressed": "#519ced"}


def us_features() -> pd.DataFrame:
    return build_features(load_prices("^GSPC").loc[SAME_START:])


def compute() -> None:
    f = us_features()
    probs, fits = walk_forward(observations(f), f.index, FIRST_FIT)
    probs.to_csv(RESULTS / "08_probs_gspc.csv", float_format="%.6f")
    fits.to_csv(RESULTS / "08_fits_gspc.csv", index=False, float_format="%.6f")


def episodes(labels: pd.Series, mood: str = "stressed", min_len: int = MIN_EPISODE) -> pd.DataFrame:
    sp = ev.spells(labels)
    return sp[(sp.mood == mood) & (sp.days >= min_len)].reset_index(drop=True)


def us_known_in_sg(us: pd.Series, sg_index: pd.DatetimeIndex) -> pd.Series:
    """For each Singapore trading day, the US mood from the latest US close
    that had already happened (i.e. the previous calendar day or earlier)."""
    shifted = us.copy()
    shifted.index = shifted.index + pd.Timedelta(days=1)  # US close of D is known on D+1
    return shifted.reindex(sg_index, method="ffill")


def lead_lag(sg_stressed: pd.Series, us_stressed: pd.Series, max_lag: int = 20) -> pd.Series:
    """Correlation of 'US stressed k Singapore trading days earlier' with
    'Singapore stressed today'. Peak at k > 0 means the US tends to go first."""
    out = {}
    for k in range(-max_lag, max_lag + 1):
        out[k] = sg_stressed.corr(us_stressed.shift(k))
    return pd.Series(out)


def episode_leads(sg_lab: pd.Series, us_lab_sg: pd.Series) -> pd.DataFrame:
    """For each Singapore stress episode: was the US already stressed when it
    began, and how many Singapore trading days earlier did the US turn stressed?"""
    rows = []
    us_st = us_lab_sg == "stressed"
    for _, ep in episodes(sg_lab).iterrows():
        pos = sg_lab.index.get_loc(ep.start)
        window = us_st.iloc[max(0, pos - 60):pos + 1]
        already = bool(us_st.iloc[pos])
        lead = None
        if already:
            # count back to when the current US stress run began
            run = 0
            while pos - run >= 0 and us_st.iloc[pos - run]:
                run += 1
            lead = run - 1
        rows.append({"sg_start": ep.start.date(), "sg_days": ep.days,
                     "us_already_stressed": already, "us_lead_days": lead,
                     "us_stressed_in_prior_60d": bool(window.iloc[:-1].any())})
    return pd.DataFrame(rows)


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def plot_markets(panels: list[tuple[str, pd.Series, pd.Series]], path: Path) -> None:
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 7.2), dpi=150, sharex=True)
    for ax, (title, close, lab) in zip(axes, panels):
        for _, sp in ev.spells(lab).iterrows():
            if SHADE[sp.mood]:
                ax.axvspan(sp.start, sp.end + pd.Timedelta(days=1), color=SHADE[sp.mood], lw=0)
        c = close.loc[lab.index[0]:lab.index[-1]]
        ax.plot(c.index, c, color=INK, lw=1.0)
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        ticks = [t for t in (500, 1000, 1500, 2000, 3000, 4000, 5000, 7000)
                 if c.min() * 0.9 <= t <= c.max() * 1.1]
        ax.set_yticks(ticks)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        style(ax)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(4))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlim(panels[0][2].index[0], panels[0][2].index[-1])
    handles = [Patch(facecolor="white", edgecolor=GRID, label="Calm"),
               Patch(facecolor=SHADE["normal"], label="Normal"),
               Patch(facecolor=SHADE["stressed"], label="Stressed")]
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.005, 0.968))
    fig.suptitle("Same method, two markets: moods on the day (walk-forward, 1993-2026)",
                 x=0.01, ha="left", y=0.995, fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_lead_lag(cc: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    colours = [INK if k > 0 else MUTED for k in cc.index]
    ax.bar(cc.index, cc.values, color=colours, width=0.7)
    best = cc.idxmax()
    ax.annotate(f"peak: US {best:+d} day{'s' if abs(best) != 1 else ''}",
                (best, cc.max()), textcoords="offset points", xytext=(0, 6),
                ha="center", fontsize=9, color=INK)
    ax.axvline(0, color=GRID, lw=1)
    ax.set_xlabel("US mood taken k Singapore trading days earlier "
                  "(0 = the US close of the night before; negative = US later)",
                  color=MUTED, fontsize=9)
    ax.set_ylabel("Correlation of 'stressed'", color=MUTED, fontsize=9)
    ax.margins(y=0.15)
    style(ax)
    ax.set_title("Who goes first? Link between US stress k days earlier and STI stress today",
                 loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def scorecard(name: str, f: pd.DataFrame, probs: pd.DataFrame, fits: pd.DataFrame,
              market: str) -> list[str]:
    lab = most_likely(probs)
    s = ev.mood_summary(lab, f.log_return)
    h = ev.headline(lab, market=market)
    sp = ev.spells(lab)
    fut = ev.future_vol(f.log_return)
    lines = [name,
             f"  {'mood':10}{'days':>7}{'avg spell':>11}{'vol in mood':>13}{'vol next20':>12}"
             f"{'P(down>5%)':>12}"]
    for mood, r in s.iterrows():
        lines.append(f"  {mood:10}{r.share_of_days:>7.0%}{r.avg_spell_days:>9.0f} d"
                     f"{r.same_day_vol:>13.0%}{r.next20_vol:>12.0%}{r.next20_big_drop:>12.0%}")
    lines += [f"  stressed on crisis days {h['stressed_in_crises']:.0%} | other days "
              f"{h['stressed_outside_crises']:.0%} | {h['mood_changes_per_year']:.1f} changes/yr"
              f" | {(sp.days <= 2).mean():.0%} of spells 1-2 days",
              f"  risk ranking: mood model {ev.rank_corr(ev.risk_score(probs, fits), fut):.2f}"
              f" vs plain 20-day vol {ev.rank_corr(f.vol_20d.loc[probs.index], fut):.2f}",
              "  crises (share of days stressed / trading days until first 'stressed'):"]
    for _, r in ev.crisis_detection(lab, market=market).iterrows():
        tag = " [control]" if r.control else ""
        share = "-" if pd.isna(r.stressed_share) else f"{r.stressed_share:.0%}"
        lines.append(f"    {r.crisis + tag:34}{share:>6}   {r.days_to_detect}")
    lines.append(f"  latest ({probs.index[-1].date()}): " + ", ".join(
        f"{m} {probs.iloc[-1][m]:.0%}" for m in probs.columns))
    return lines


def report() -> None:
    us_f = us_features()
    sg_f = build_features(load_prices("^STI"))
    us_p = pd.read_csv(RESULTS / "08_probs_gspc.csv", index_col=0, parse_dates=True)
    us_fits = pd.read_csv(RESULTS / "08_fits_gspc.csv")
    sg_p = pd.read_csv(RESULTS / f"05_probs_{DEFAULT_VARIANT}.csv", index_col=0,
                       parse_dates=True)
    sg_fits = pd.read_csv(RESULTS / f"05_fits_{DEFAULT_VARIANT}.csv")
    us_p, sg_p = us_p.loc[SCORE_FROM:], sg_p.loc[SCORE_FROM:]
    end = min(us_p.index[-1], sg_p.index[-1] + pd.Timedelta(days=0))
    us_lab, sg_lab = most_likely(us_p), most_likely(sg_p)

    lines = ["STEP 8: SAME METHOD ON THE US MARKET (S&P 500), NOTHING RE-TUNED",
             "Inputs: daily moves + 20-day vol, 3 moods, monthly walk-forward refits, "
             "history from 1988 for both markets, scored from 1993.", ""]
    lines += scorecard("US: S&P 500", us_f, us_p, us_fits, "^GSPC") + [""]
    lines += scorecard("SINGAPORE: STI (from Step 5, for side-by-side)", sg_f, sg_p,
                       sg_fits, "^STI") + [""]

    # ---- how the moods compare
    us_par = us_fits.iloc[-1]
    sg_par = sg_fits.iloc[-1]
    lines += ["WHAT EACH MOOD MEANS IN EACH MARKET (latest refit, bumpiness % a year)",
              f"  {'mood':10}{'STI':>8}{'S&P 500':>10}"]
    for m in ["calm", "normal", "stressed"]:
        lines.append(f"  {m:10}{sg_par[f'{m}_vol']:>8.0%}{us_par[f'{m}_vol']:>10.0%}")
    lines.append("")

    # ---- contagion, aligned so only US closes already known in Singapore count
    sg_lab = sg_lab.loc[:end]
    us_in_sg = us_known_in_sg(us_lab, sg_lab.index)
    sg_st = (sg_lab == "stressed").astype(float)
    us_st = (us_in_sg == "stressed").astype(float)
    both = (sg_st * us_st).mean()
    lines += ["DO STORMS SPREAD? (US mood = latest US close already known in Singapore)",
              f"  STI stressed {sg_st.mean():.0%} of days, US stressed {us_st.mean():.0%}; "
              f"both at once {both:.0%}",
              f"  If the US is stressed, the STI is too {sg_st[us_st == 1].mean():.0%} of the "
              f"time (vs {sg_st[us_st == 0].mean():.0%} when the US is not)",
              f"  If the STI is stressed, the US is too {us_st[sg_st == 1].mean():.0%} of the "
              f"time (vs {us_st[sg_st == 0].mean():.0%} when the STI is not)"]
    cc = lead_lag(sg_st, us_st)
    lines.append(f"  Strongest link when the US mood is taken {cc.idxmax():+d} Singapore "
                 f"trading days earlier (correlation {cc.max():.2f}; same-day {cc[0]:.2f})")
    eps = episode_leads(sg_lab, us_in_sg)
    already = eps.us_already_stressed.mean()
    leads = eps.us_lead_days.dropna()
    prior60_base = us_st.shift(1).rolling(60, min_periods=1).max().mean()
    # the reverse: when a US stress episode begins, was the STI already stressed?
    # (the STI closes before the US on the same calendar day)
    sg_in_us = (sg_lab == "stressed").reindex(us_lab.loc[:end].index, method="ffill")
    us_eps = episodes(us_lab.loc[:end])
    sg_first = np.mean([bool(sg_in_us.loc[s]) for s in us_eps.start])
    lines += [f"  STI stress episodes (>= {MIN_EPISODE} days): {len(eps)}. The US was already "
              f"stressed when {already:.0%} of them began (on a random day it is stressed "
              f"{us_st.mean():.0%} of the time)"
              + (f"; median {leads.median():.0f} trading days earlier." if len(leads) else "."),
              f"  US stressed at some point in the 60 days before: "
              f"{eps.us_stressed_in_prior_60d.mean():.0%} of STI episodes "
              f"(random-day rate {prior60_base:.0%})",
              f"  The other way round - US stress episodes: {len(us_eps)}. The STI was already "
              f"stressed when {sg_first:.0%} of them began (random-day rate {sg_st.mean():.0%})",
              "", "  STI episodes:"]
    for _, r in eps.iterrows():
        lead = ("US already stressed, turned "
                f"{int(r.us_lead_days)} d earlier") if r.us_already_stressed else "STI first"
        lines.append(f"    {r.sg_start}  {r.sg_days:>4} d   {lead}")
    (REPORTS / "08_report.txt").write_text("\n".join(lines), encoding="utf-8")

    plot_markets([("Straits Times Index (log scale)", sg_f.close, sg_lab),
                  ("S&P 500 (log scale)", us_f.close, us_lab.loc[:end])],
                 REPORTS / "08_sti_vs_us.png")
    plot_lead_lag(cc, REPORTS / "08_who_goes_first.png")
    print("\n".join(lines))


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    if "--report" not in sys.argv:
        compute()
    report()


if __name__ == "__main__":
    main()
