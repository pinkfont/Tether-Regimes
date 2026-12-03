"""Step 7: the finished output - today's mood, the mood table, plain-English
odds and the final charts. Also sets up the saved state the daily bot uses.

Run from the project root:
  python scripts/07_results.py            # first run: builds state from Step 5
  python scripts/07_results.py --reinit   # rebuild state from Step 5 results
Outputs:
  results/model_state.json, results/history.csv  - the live state (see live.py)
  reports/07_today.txt        - today's plain-English summary (= Telegram text)
  reports/07_mood_table.md    - the per-mood table and odds, README-ready
  reports/07_regimes.png      - 1993-today, coloured by mood
  reports/07_last_year.png    - the last 12 months, coloured by mood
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
from tether import evaluate as ev  # noqa: E402
from tether import live  # noqa: E402
from tether.data import load_prices  # noqa: E402
from tether.features import build_features  # noqa: E402
from tether.model import DEFAULT_VARIANT, most_likely  # noqa: E402

REPORTS = ROOT / "reports"
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
SHADE = {"calm": None, "normal": "#cce3fd", "stressed": "#519ced"}


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def plot_regimes(f: pd.DataFrame, labels: pd.Series, path: Path, title: str,
                 log_scale: bool, date_fmt: str, locator) -> None:
    f = f.loc[labels.index[0]:labels.index[-1]]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), dpi=150, sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.6]})
    for ax in (ax1, ax2):
        for _, sp in ev.spells(labels).iterrows():
            if SHADE[sp.mood]:
                ax.axvspan(sp.start, sp.end + pd.Timedelta(days=1), color=SHADE[sp.mood], lw=0)
        style(ax)
    ax1.plot(f.index, f.close, color=INK, lw=1.0)
    if log_scale:
        ax1.set_yscale("log")
        ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax1.set_yticks([t for t in (1000, 1500, 2000, 3000, 4000, 5000, 6000)
                        if f.close.min() * 0.9 <= t <= f.close.max() * 1.1])
    ax1.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax1.set_title("Straits Times Index" + (" (log scale)" if log_scale else ""),
                  loc="left", fontsize=10.5, color=INK)
    ax2.plot(f.index, f.vol_20d * 100, color=INK, lw=0.9)
    ax2.set_ylim(bottom=0)
    ax2.set_title("Bumpiness: 20-day volatility (% a year)", loc="left", fontsize=10.5,
                  color=INK)
    ax2.xaxis.set_major_locator(locator)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter(date_fmt))
    ax2.set_xlim(f.index[0], f.index[-1])
    handles = [Patch(facecolor="white", edgecolor=GRID, label="Calm"),
               Patch(facecolor=SHADE["normal"], label="Normal"),
               Patch(facecolor=SHADE["stressed"], label="Stressed")]
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.005, 0.968))
    fig.suptitle(title, x=0.01, ha="left", y=0.995, fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def mood_table_markdown(r: live.RegimeReport, first_day: pd.Timestamp) -> str:
    t, tr = r.mood_table, r.transitions
    lines = [f"Moods as Tether Regimes would have shown them on the day, "
             f"{first_day:%b %Y} - {r.date:%b %Y} (walk-forward, no future data).", "",
             "| Mood | Share of days | Usually lasts | Bumpiness while in it | "
             "Avg return while in it (a year) | Bumpiness of next 20 days | "
             "Next 20 days end >5% lower |",
             "|---|---|---|---|---|---|---|"]
    for mood, x in t.iterrows():
        lines.append(f"| {mood.capitalize()} | {x.share_of_days:.0%} | "
                     f"~{x.avg_spell_days:.0f} trading days | {x.same_day_vol:.0%} | "
                     f"{x.avg_return_ann:+.0%} | {x.next20_vol:.0%} | "
                     f"{x.next20_big_drop:.0%} |")
    lines += ["", "**Odds of tomorrow's mood, given today's** (how often it actually "
              "happened):", "",
              "| Today ↓ / Tomorrow → | " + " | ".join(m.capitalize() for m in tr.columns) + " |",
              "|---|" + "---|" * len(tr.columns)]
    for mood, row in tr.iterrows():
        lines.append(f"| **{mood.capitalize()}** | "
                     + " | ".join(f"{v:.1%}" for v in row) + " |")
    lines += ["", "In plain words:"]
    for mood, row in tr.iterrows():
        others = ", ".join(f"{row[m]:.1%} {m}" for m in tr.columns if m != mood)
        lines.append(f"- If **{mood}** today: {row[mood]:.1%} chance still {mood} tomorrow "
                     f"({others}).")
    lines += ["", "_'Avg return while in it' describes what happened during each mood; "
              "the 'next 20 days' columns show the mood does not predict direction, "
              "only bumpiness._"]
    return "\n".join(lines)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    f = build_features(load_prices("^STI"))
    if "--reinit" in sys.argv or not live.MODEL_FILE.exists():
        live.initialise(f, ROOT / "results" / f"05_probs_{DEFAULT_VARIANT}.csv")
    hist, log = live.update(f)
    report = live.current_regime(f, hist)
    text = live.summary_text(report)
    (REPORTS / "07_today.txt").write_text(text, encoding="utf-8")
    (REPORTS / "07_mood_table.md").write_text(
        mood_table_markdown(report, hist.index[0]), encoding="utf-8")

    labels = most_likely(hist)
    plot_regimes(f, labels, REPORTS / "07_regimes.png",
                 f"Tether Regimes: the STI's mood on the day, {labels.index[0]:%Y}-"
                 f"{labels.index[-1]:%Y}", True, "%Y", mdates.YearLocator(4))
    last_year = labels.loc[labels.index[-1] - pd.DateOffset(years=1):]
    plot_regimes(f, last_year, REPORTS / "07_last_year.png",
                 f"Tether Regimes: the last 12 months (to {labels.index[-1]:%d %b %Y})",
                 False, "%b %Y", mdates.MonthLocator(interval=2))
    print(text)
    print()
    print((REPORTS / "07_mood_table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
