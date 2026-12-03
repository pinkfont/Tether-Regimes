"""Step 5: the honest test - walk-forward refits + forward filtering.

Run from the project root:
  python scripts/05_walkforward.py          # compute (slow, ~10-20 min) + report
  python scripts/05_walkforward.py --report # report only, from saved results

The model first learns from Jan 1988 - Dec 1992 (5 years), then from 1993 on it
is refitted at every month end on all data up to that day, and labels the next
month's days using only past data. Everything is scored from Jan 1993.

Outputs:
  results/05_probs_<variant>.csv  - day-by-day mood probabilities (no lookahead)
  results/05_fits_<variant>.csv   - one row per monthly refit
  reports/05_walkforward.png      - price coloured by the live-style HMM mood
  reports/05_covid_compare.png    - COVID: baseline vs HMM, side by side
  reports/05_report.txt           - the fair scorecard
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tether import baseline  # noqa: E402
from tether import evaluate as ev  # noqa: E402
from tether.crises import CONTROLS, CRISES  # noqa: E402
from tether.data import load_prices  # noqa: E402
from tether.features import build_features  # noqa: E402
from tether.model import most_likely, observations  # noqa: E402
from tether.walkforward import walk_forward  # noqa: E402

REPORTS, RESULTS = ROOT / "reports", ROOT / "results"
FIRST_FIT = "1992-12-31"
SCORE_FROM = "1993-01-01"
VARIANTS = {"returns": "HMM: daily moves only",
            "returns_vol": "HMM: daily moves + 20-day vol"}
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
SHADE = {"calm": None, "normal": "#cce3fd", "stressed": "#519ced"}
CRISIS_COLOUR = "#f2c6a8"


def compute(f: pd.DataFrame) -> None:
    RESULTS.mkdir(exist_ok=True)
    for variant in VARIANTS:
        print(f"Walk-forward: {variant}")
        probs, fits = walk_forward(observations(f, variant), f.index, FIRST_FIT)
        probs.to_csv(RESULTS / f"05_probs_{variant}.csv", float_format="%.6f")
        fits.to_csv(RESULTS / f"05_fits_{variant}.csv", index=False, float_format="%.6f")


def load(variant: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"05_probs_{variant}.csv", index_col=0, parse_dates=True)


def risk_score_hmm(probs: pd.DataFrame, variant: str) -> pd.Series:
    fits = pd.read_csv(RESULTS / f"05_fits_{variant}.csv")
    return ev.risk_score(probs, fits)


def block(name: str, labels: pd.Series, f: pd.DataFrame, score: pd.Series,
          fut_vol: pd.Series) -> list[str]:
    s = ev.mood_summary(labels, f.log_return)
    h = ev.headline(labels)
    sp = ev.spells(labels)
    det = ev.crisis_detection(labels)
    lines = [name,
             f"  {'mood':10}{'days':>7}{'avg spell':>11}{'vol next20':>12}"
             f"{'ret next20':>12}{'P(down>5%)':>12}"]
    for mood, r in s.iterrows():
        lines.append(f"  {mood:10}{r.share_of_days:>7.0%}{r.avg_spell_days:>9.0f} d"
                     f"{r.next20_vol:>12.0%}{r.next20_return:>+12.1%}"
                     f"{r.next20_big_drop:>12.0%}")
    lines += [f"  stressed on crisis days {h['stressed_in_crises']:.0%} | other days "
              f"{h['stressed_outside_crises']:.0%} | {h['mood_changes_per_year']:.1f} "
              f"mood changes/yr | {(sp.days <= 2).mean():.0%} of spells 1-2 days",
              f"  risk-ranking score (Spearman vs next-20-day vol): "
              f"{ev.rank_corr(score, fut_vol):.2f}",
              "  crises (share of days stressed / trading days until first 'stressed'):"]
    for _, r in det.iterrows():
        tag = " [control]" if r.control else ""
        share = "-" if pd.isna(r.stressed_share) else f"{r.stressed_share:.0%}"
        lines.append(f"    {r.crisis + tag:34}{share:>6}   {r.days_to_detect}")
    return lines


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def shade(ax, labels: pd.Series) -> None:
    for _, sp in ev.spells(labels).iterrows():
        if SHADE[sp.mood]:
            ax.axvspan(sp.start, sp.end + pd.Timedelta(days=1), color=SHADE[sp.mood], lw=0)


def legend(fig, extra: bool = True) -> None:
    handles = [Patch(facecolor="white", edgecolor=GRID, label="Calm"),
               Patch(facecolor=SHADE["normal"], label="Normal"),
               Patch(facecolor=SHADE["stressed"], label="Stressed")]
    if extra:
        handles += [Patch(facecolor=CRISIS_COLOUR, label="Known crisis"),
                    Patch(facecolor=GRID, label="Control (should NOT be stressed)")]
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False,
               fontsize=9, bbox_to_anchor=(0.005, 0.965))


def plot_main(f: pd.DataFrame, probs: pd.DataFrame, labels: pd.Series, title: str,
              path: Path) -> None:
    f = f.loc[labels.index[0]:]
    fig, (ax1, axs, ax2) = plt.subplots(3, 1, figsize=(12, 7.5), dpi=150, sharex=True,
                                        gridspec_kw={"height_ratios": [5, 0.35, 2.6]})
    shade(ax1, labels)
    ax1.plot(f.index, f.close, color=INK, lw=1.0)
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_title("STI (log scale), background = mood the model would have shown ON THE DAY",
                  loc="left", fontsize=10.5, color=INK)
    style(ax1)
    for name, s, e in CRISES:
        axs.axvspan(pd.Timestamp(s), pd.Timestamp(e),
                    color=GRID if name in CONTROLS else CRISIS_COLOUR, lw=0)
    axs.set_yticks([])
    axs.set_ylabel("answer\nkey", rotation=0, ha="right", va="center", fontsize=8, color=MUTED)
    for side in ("top", "right", "left", "bottom"):
        axs.spines[side].set_visible(False)
    ax2.fill_between(probs.index, probs["stressed"] * 100, 0, color=SHADE["stressed"], lw=0)
    ax2.set_ylim(0, 100)
    ax2.set_title("P(stressed) on the day (%), from past data only", loc="left",
                  fontsize=10.5, color=INK)
    style(ax2)
    ax2.xaxis.set_major_locator(mdates.YearLocator(4))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.set_xlim(f.index[0], f.index[-1])
    legend(fig)
    fig.suptitle(title, x=0.01, ha="left", y=0.995, fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_covid(f: pd.DataFrame, models: dict[str, pd.Series], path: Path) -> None:
    start, end = "2019-11-01", "2020-12-31"
    sub = f.loc[start:end]
    fig, axes = plt.subplots(len(models), 1, figsize=(12, 2.6 * len(models)), dpi=150,
                             sharex=True)
    for ax, (name, lab) in zip(axes, models.items()):
        shade(ax, lab.loc[start:end])
        ax.plot(sub.index, sub.close, color=INK, lw=1.0)
        ax.set_title(name, loc="left", fontsize=10.5, color=INK)
        style(ax)
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[-1].set_xlim(sub.index[0], sub.index[-1])
    legend(fig, extra=False)
    fig.suptitle("COVID crash, as each method would have called it on the day",
                 x=0.01, ha="left", y=0.995, fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def report(f: pd.DataFrame) -> None:
    fut_vol = ev.future_vol(f.log_return)
    fs = f.loc[SCORE_FROM:]
    base = baseline.label(f.vol_20d).loc[SCORE_FROM:]
    base_score = base.map({"calm": 0, "normal": 1, "stressed": 2}).astype(float)

    lines = ["WALK-FORWARD SCORECARD - every label uses only data available on that day",
             f"Scored {fs.index[0].date()} to {fs.index[-1].date()}. HMMs refitted monthly "
             "on all data up to the previous month end.",
             "Risk-ranking score: 1 = perfectly ranks which months will be bumpiest, "
             "0 = no better than random.", ""]
    lines += [f"REFERENCE: just today's 20-day volatility as the risk score: "
              f"{ev.rank_corr(fs.vol_20d, fut_vol):.2f}", ""]
    lines += block("BASELINE RULE", base, f, base_score, fut_vol) + [""]
    labelled = {"Baseline rule": base}
    for variant, name in VARIANTS.items():
        probs = load(variant).loc[SCORE_FROM:]
        lab = most_likely(probs)
        labelled[name] = lab
        lines += block(name.upper(), lab, f, risk_score_hmm(probs, variant), fut_vol) + [""]
        fits = pd.read_csv(RESULTS / f"05_fits_{variant}.csv")
        lines.append(f"  refits: {len(fits)}; stressed-mood volatility ranged "
                     f"{fits.stressed_vol.min():.0%}-{fits.stressed_vol.max():.0%}, "
                     f"calm {fits.calm_vol.min():.0%}-{fits.calm_vol.max():.0%}")
        last = probs.iloc[-1]
        lines.append(f"  latest ({probs.index[-1].date()}): "
                     + ", ".join(f"{m} {last[m]:.0%}" for m in probs.columns))
        lines.append("")
        plot_main(f, probs, lab, f"Walk-forward {name} (fair test, 1993-2026)",
                  REPORTS / f"05_walkforward_{variant}.png")
    plot_covid(f, labelled, REPORTS / "05_covid_compare.png")
    (REPORTS / "05_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    f = build_features(load_prices("^STI"))
    if "--report" not in sys.argv:
        compute(f)
    report(f)


if __name__ == "__main__":
    main()
