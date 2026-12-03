"""Step 3: the 'dumb baseline' - two volatility cut-offs set from past data only.

Run from the project root:  python scripts/03_baseline.py
Outputs:
  reports/03_baseline.png        - 39 years, background coloured by mood
  reports/03_baseline_covid.png  - zoom on 2019-2021 to show lag and flicker
  reports/03_baseline_report.txt - the scores the HMM will have to beat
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

REPORTS = ROOT / "reports"
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
# One hue, light -> dark, because the moods are ordered (calm < normal < stressed).
MOOD_COLOURS = {"calm": None, "normal": "#cce3fd", "stressed": "#519ced"}
CRISIS_COLOUR = "#f2c6a8"


def shade_moods(ax, labels: pd.Series) -> None:
    for _, sp in ev.spells(labels).iterrows():
        colour = MOOD_COLOURS[sp.mood]
        if colour:
            ax.axvspan(sp.start, sp.end + pd.Timedelta(days=1), color=colour, lw=0)


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def plot(f: pd.DataFrame, labels: pd.Series, path: Path, title: str,
         start: str | None = None, end: str | None = None, year_step: int = 4,
         log_scale: bool = True) -> None:
    th = baseline.thresholds(f.vol_20d).loc[start:end]
    f = f.loc[start:end]
    labels = labels.loc[start:end]
    fig, (ax1, ax_strip, ax2) = plt.subplots(
        3, 1, figsize=(12, 7.5), dpi=150, sharex=True,
        gridspec_kw={"height_ratios": [5, 0.35, 3]})

    shade_moods(ax1, labels)
    ax1.plot(f.index, f.close, color=INK, lw=1.0)
    if log_scale:
        ax1.set_yscale("log")
        ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    scale_note = "log scale" if log_scale else "linear scale"
    ax1.set_title(f"STI level ({scale_note}), background = mood given by the baseline rule",
                  loc="left", fontsize=10.5, color=INK)
    style(ax1)

    for name, s, e in CRISES:
        ax_strip.axvspan(pd.Timestamp(s), pd.Timestamp(e),
                         color=GRID if name in CONTROLS else CRISIS_COLOUR, lw=0)
    ax_strip.set_yticks([])
    ax_strip.set_ylabel("answer\nkey", rotation=0, ha="right", va="center",
                        fontsize=8, color=MUTED)
    for side in ("top", "right", "left", "bottom"):
        ax_strip.spines[side].set_visible(False)

    shade_moods(ax2, labels)
    ax2.plot(f.index, f.vol_20d * 100, color=INK, lw=0.9)
    ax2.plot(th.index, th.stressed_above * 100, color=INK, lw=0.9, ls="--")
    ax2.plot(th.index, th.calm_below * 100, color=MUTED, lw=0.9, ls=":")
    ax2.set_title("20-day volatility (%) with the cut-offs: dashed = 'stressed above', "
                  "dotted = 'calm below'", loc="left", fontsize=10.5, color=INK)
    style(ax2)

    ax2.xaxis.set_major_locator(mdates.YearLocator(year_step) if year_step
                                else mdates.MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y" if year_step else "%b %Y"))
    ax2.set_xlim(f.index[0], f.index[-1])

    handles = [Patch(facecolor="white", edgecolor=GRID, label="Calm"),
               Patch(facecolor=MOOD_COLOURS["normal"], label="Normal"),
               Patch(facecolor=MOOD_COLOURS["stressed"], label="Stressed"),
               Patch(facecolor=CRISIS_COLOUR, label="Known crisis (answer key)"),
               Patch(facecolor=GRID, label="Control (should NOT be stressed)")]
    fig.legend(handles=handles, loc="upper left", ncol=5, frameon=False, fontsize=9,
               bbox_to_anchor=(0.005, 0.965))
    fig.suptitle(title, x=0.01, ha="left", y=0.995, fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_report(f: pd.DataFrame, labels: pd.Series, path: Path) -> None:
    summ = ev.mood_summary(labels, f.log_return)
    det = ev.crisis_detection(labels)
    head = ev.headline(labels)
    sp = ev.spells(labels)
    th = baseline.thresholds(f.vol_20d).iloc[-1]
    p = lambda x: f"{x:.0%}"  # noqa: E731
    lines = [
        "BASELINE RULE: stressed if 20-day vol > 80th percentile of all past days,",
        "calm if < 33rd percentile, normal otherwise. Cut-offs use only earlier days.",
        f"Labelled from {labels.dropna().index[0].date()} (first ~2 years = warm-up).",
        "",
        "PER MOOD (next20 = the 20 trading days AFTER the label, i.e. unknown on the day;",
        "P(down>5%) = chance the close 20 trading days later is more than 5% lower)",
        "",
        f"{'mood':10}{'days':>7}{'avg spell':>11}{'vol now':>9}"
        f"{'vol next20':>12}{'ret next20':>12}{'P(down>5%)':>12}",
    ]
    for mood, r in summ.iterrows():
        lines.append(f"{mood:10}{p(r.share_of_days):>7}{r.avg_spell_days:>9.0f} d"
                     f"{p(r.same_day_vol):>9}{p(r.next20_vol):>12}"
                     f"{r.next20_return:>+12.1%}{p(r.next20_big_drop):>12}")
    lines += ["", "CRISIS CHECK (days_to_detect = trading days from window start "
              "to first 'stressed')", ""]
    det = det.assign(
        stressed_share=det.stressed_share.map(lambda x: "-" if pd.isna(x) else p(x)),
        crisis=[c + (" [CONTROL: should NOT be stressed]" if ctl else "")
                for c, ctl in zip(det.crisis, det.control)]).drop(columns="control")
    lines.append(det.to_string(index=False))
    lines += ["", "HEADLINE NUMBERS (the HMM must beat these)",
              f"  stressed on crisis days:        {p(head['stressed_in_crises'])}"
              "   (control window excluded)",
              f"  stressed on non-crisis days:    {p(head['stressed_outside_crises'])}",
              f"  mood changes per year:          {head['mood_changes_per_year']:.1f}",
              f"  spells lasting 1-2 days:        {p((sp.days <= 2).mean())}",
              "", f"TODAY ({labels.index[-1].date()}): {labels.iloc[-1].upper()}  "
              f"(vol {f.vol_20d.iloc[-1]:.1%}; calm below {th.calm_below:.1%}, "
              f"stressed above {th.stressed_above:.1%})"]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    f = build_features(load_prices("^STI"))
    labels = baseline.label(f.vol_20d)
    write_report(f, labels, REPORTS / "03_baseline_report.txt")
    plot(f, labels, REPORTS / "03_baseline.png",
         "Baseline rule: market mood from two volatility cut-offs, 1990-2026",
         start="1990-02-09")
    plot(f, labels, REPORTS / "03_baseline_covid.png",
         "Zoom: the baseline during COVID (Jul 2019 - Jun 2021)",
         start="2019-07-01", end="2021-06-30", year_step=0, log_scale=False)
    print((REPORTS / "03_baseline_report.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
