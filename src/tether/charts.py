"""Shared chart drawing (used by the Step 7 report and the website)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from tether import evaluate as ev  # noqa: E402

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
