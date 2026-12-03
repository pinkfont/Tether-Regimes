"""Step 2: compute the three daily readings and see how they behave in crises.

Run from the project root:  python scripts/02_features.py
Outputs:
  reports/02_features.png        - the three readings over 39 years, crises shaded
  reports/02_feature_stats.txt   - crisis vs normal comparison + 'stickiness' checks
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tether.crises import CONTROLS, CRISES, crisis_mask  # noqa: E402
from tether.data import load_prices  # noqa: E402
from tether.features import build_features  # noqa: E402

REPORTS = ROOT / "reports"
INK, MUTED, GRID, BAND = "#1f2328", "#6e7781", "#d0d7de", "#f2c6a8"




def write_stats(f: pd.DataFrame, path: Path) -> None:
    m = crisis_mask(f.index)
    pct = lambda x: f"{x * 100:.1f}%"  # noqa: E731
    lines = ["CRISIS vs NORMAL (crisis = inside the answer-key windows; the 2022 "
             "control window counts as normal)", ""]
    lines.append(f"{'':28}{'crisis':>10}{'normal':>10}")
    lines.append(f"{'Median 20-day volatility':28}{pct(f[m].vol_20d.median()):>10}"
                 f"{pct(f[~m].vol_20d.median()):>10}")
    lines.append(f"{'Average size of daily move':28}"
                 f"{f[m].log_return.abs().mean() * 100:>9.2f}%"
                 f"{f[~m].log_return.abs().mean() * 100:>9.2f}%")
    lines.append(f"{'Median 1-year drawdown':28}{pct(f[m].drawdown_1y.median()):>10}"
                 f"{pct(f[~m].drawdown_1y.median()):>10}")
    lines += ["", "PER CRISIS", ""]
    rows = []
    for name, s, e in CRISES:
        sub = f[(f.index >= s) & (f.index <= e)]
        rows.append({"crisis": name, "median vol": pct(sub.vol_20d.median()),
                     "worst drawdown": pct(sub.drawdown_1y.min())})
    lines.append(pd.DataFrame(rows).to_string(index=False))

    # Stickiness: is today's reading informative about the NEXT month?
    fut_vol = f.vol_20d.shift(-20)          # volatility of the following 20 days
    top = f.vol_20d.quantile(0.9)
    ok = fut_vol.notna()
    hi_now, hi_next = f.vol_20d >= top, fut_vol >= top
    lines += ["", "STICKINESS (does today tell us about later?)", "",
              f"Chance next month's vol is in the top 10%: "
              f"{hi_next[ok].mean():.0%} normally, "
              f"{hi_next[ok & hi_now].mean():.0%} if this month's already is",
              f"Correlation of this month's vol with next month's: "
              f"{f.vol_20d.corr(fut_vol):.2f}",
              f"Correlation of today's return with tomorrow's: "
              f"{f.log_return.corr(f.log_return.shift(-1)):.2f}"]
    last = f.iloc[-1]
    lines += ["", f"LATEST ({f.index[-1].date()})",
              f"Daily move {last.log_return * 100:+.2f}%, "
              f"20-day vol {pct(last.vol_20d)} "
              f"(higher than {(f.vol_20d <= last.vol_20d).mean():.0%} of all days), "
              f"drawdown {pct(last.drawdown_1y)} "
              f"(deeper than {(f.drawdown_1y >= last.drawdown_1y).mean():.0%} of all days)"]
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_features(f: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), dpi=150, sharex=True)
    panels = [
        ("log_return", "1. Daily move (log return, %)", "line_spiky"),
        ("vol_20d", "2. Bumpiness: 20-day volatility (annualised, %)", "line"),
        ("drawdown_1y", "3. Drawdown: distance below 1-year high (%)", "area"),
    ]
    for ax, (col, title, kind) in zip(axes, panels):
        for name, s, e in CRISES:
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e),
                       color=GRID if name in CONTROLS else BAND, alpha=0.6, lw=0)
        y = f[col] * 100
        if kind == "area":
            ax.fill_between(f.index, y, 0, color=INK, alpha=0.25, lw=0)
            ax.plot(f.index, y, color=INK, lw=0.8)
        else:
            ax.plot(f.index, y, color=INK, lw=0.5 if kind == "line_spiky" else 1.0)
        if col == "log_return":
            ax.set_ylim(-11, 11)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.axhline(0, color=GRID, lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(4))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlim(f.index[0] - pd.Timedelta(days=90),
                      f.index[-1] + pd.Timedelta(days=90))
    fig.suptitle("STI: the three daily readings — orange = known stress periods, grey = 2022 control",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    f = build_features(load_prices("^STI"))
    write_stats(f, REPORTS / "02_feature_stats.txt")
    plot_features(f, REPORTS / "02_features.png")
    print((REPORTS / "02_feature_stats.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
