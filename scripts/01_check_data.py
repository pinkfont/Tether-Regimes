"""Step 1: check the price data and draw the 'before' chart.

Run from the project root:  python scripts/01_check_data.py
Outputs:
  reports/01_data_quality.txt   - plain-text quality report
  reports/01_sti_history.png    - STI price history with known crises shaded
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
from tether.crises import CONTROLS, CRISES  # noqa: E402
from tether.data import load_prices, quality_report  # noqa: E402

REPORTS = ROOT / "reports"


INK = "#1f2328"
MUTED = "#6e7781"
BAND = "#f2c6a8"


def write_report(prices: pd.Series, path: Path) -> None:
    rep = quality_report(prices)
    lines = [
        f"Ticker: {prices.name}",
        f"Date range: {rep['first_date']} to {rep['last_date']}  ({rep['rows']} trading days)",
        "",
        "Trading days per year, and share of days where the price did not move at all:",
    ]
    table = pd.DataFrame({"days": rep["days_per_year"],
                          "flat_share": rep["flat_day_share_per_year"]})
    lines.append(table.to_string())
    lines += ["", f"Days with exactly the same close as the day before: {rep['flat_days']}",
              "", "Runs of 3+ identical closes in a row (possible filled-in data):"]
    runs = rep["stale_runs"]
    lines.append(runs.to_string(index=False) if len(runs) else "  none")
    lines += ["", "Ten biggest single-day moves (log return):"]
    lines.append(rep["biggest_moves"].round(4).to_string())
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_history(prices: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
    for name, start, end in CRISES:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        if e < prices.index[0] or s > prices.index[-1]:
            continue
        ax.axvspan(s, e, color="#d0d7de" if name in CONTROLS else BAND, alpha=0.6, lw=0)
        label = f"{name} (control)" if name in CONTROLS else name
        ax.text(s + (e - s) / 2, 1.01, label, transform=ax.get_xaxis_transform(),
                rotation=35, ha="left", va="bottom", fontsize=7.5, color=MUTED)
    ax.plot(prices.index, prices.values, color=INK, lw=1.2)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([1000, 1500, 2000, 3000, 4000, 5000])
    ax.set_ylim(prices.min() * 0.92, prices.max() * 1.06)
    ax.set_xlim(prices.index[0] - pd.Timedelta(days=120), prices.index[-1] + pd.Timedelta(days=120))
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", color="#d0d7de", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#d0d7de")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_ylabel("STI level (log scale)", color=MUTED, fontsize=9)
    ax.set_title("Straits Times Index, daily close — orange = known stress periods, grey = control",
                 loc="left", fontsize=12, color=INK, pad=70)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    prices = load_prices("^STI")
    write_report(prices, REPORTS / "01_data_quality.txt")
    plot_history(prices, REPORTS / "01_sti_history.png")
    print((REPORTS / "01_data_quality.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
