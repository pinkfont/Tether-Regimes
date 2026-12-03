"""Step 6: how many moods? 2 vs 3 vs 4, judged two ways.

1. BIC (fit on all data): does an extra mood explain the data enough to be
   worth the extra numbers it needs? Lower BIC = better.
2. The walk-forward scorecard from Step 5: does an extra mood make the LIVE
   tool better (catch crises, flicker less, rank future risk)?

All runs use the chosen inputs: daily moves + 20-day volatility.

Run from the project root:
  python scripts/06_n_moods.py          # compute (~15 min) + report
  python scripts/06_n_moods.py --report # report only, from saved results
Outputs:
  results/06_bic.csv (2-6 moods), results/06_probs_k{2,4}.csv, results/06_fits_k{2,4}.csv
  reports/06_bic.png, reports/06_n_moods.png, reports/06_report.txt
"""

from __future__ import annotations

import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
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
from tether.data import load_prices  # noqa: E402
from tether.features import build_features  # noqa: E402
from tether.model import DEFAULT_VARIANT, bic, fit_hmm, most_likely, n_parameters, observations  # noqa: E402
from tether.walkforward import walk_forward  # noqa: E402

REPORTS, RESULTS = ROOT / "reports", ROOT / "results"
FIRST_FIT, SCORE_FROM = "1992-12-31", "1993-01-01"
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
SHADE = {"calm": None, "normal": "#cce3fd", "elevated": "#9dc8f7", "stressed": "#519ced"}


def _walk(k: int) -> int:
    f = build_features(load_prices("^STI"))
    probs, fits = walk_forward(observations(f), f.index, FIRST_FIT, n_states=k,
                               verbose=False)
    probs.to_csv(RESULTS / f"06_probs_k{k}.csv", float_format="%.6f")
    fits.to_csv(RESULTS / f"06_fits_k{k}.csv", index=False, float_format="%.6f")
    return k


def compute_bic(f: pd.DataFrame) -> None:
    """BIC for 2-6 moods, for the chosen inputs and (for contrast) returns only."""
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for variant in [DEFAULT_VARIANT, "returns"]:
        X = observations(f.loc["1990-02-09":], variant)
        for k in [2, 3, 4, 5, 6]:
            hmm = fit_hmm(X, n_states=k, n_starts=10)
            rows.append({"variant": variant, "moods": k,
                         "log_likelihood": hmm.log_likelihood,
                         "parameters": n_parameters(k, X.shape[1]), "bic": bic(hmm, X)})
            print(f"  BIC {variant} k={k}: {rows[-1]['bic']:.1f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "06_bic.csv", index=False)


def compute(f: pd.DataFrame) -> None:
    compute_bic(f)
    print("  walk-forward k=2 and k=4 in parallel ...", flush=True)
    # "spawn" starts each worker fresh; the default "fork" can freeze when the
    # maths library already has threads running.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        for k in pool.map(_walk, [2, 4]):
            print(f"  walk-forward k={k} done", flush=True)


def load_probs(k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if k == 3:  # the Step 5 run of the chosen model
        return (pd.read_csv(RESULTS / f"05_probs_{DEFAULT_VARIANT}.csv", index_col=0,
                            parse_dates=True),
                pd.read_csv(RESULTS / f"05_fits_{DEFAULT_VARIANT}.csv"))
    return (pd.read_csv(RESULTS / f"06_probs_k{k}.csv", index_col=0, parse_dates=True),
            pd.read_csv(RESULTS / f"06_fits_k{k}.csv"))


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def plot_bic(b_all: pd.DataFrame, path: Path) -> None:
    panels = [(DEFAULT_VARIANT, "Chosen inputs: daily moves + 20-day vol"),
              ("returns", "For contrast: daily moves only")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    for ax, (variant, title) in zip(axes, panels):
        b = b_all[b_all.variant == variant]
        ax.plot(b.moods, b.bic, color=INK, lw=2, marker="o", markersize=8)
        best = b.loc[b.bic.idxmin()]
        ax.plot([best.moods], [best.bic], marker="o", markersize=13, mfc="none",
                mec=INK, mew=1.5)
        for _, r in b.iterrows():
            ax.annotate(f"{r.bic:,.0f}", (r.moods, r.bic), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(b.moods)
        ax.set_xlabel("Number of moods", color=MUTED, fontsize=9)
        ax.margins(y=0.18)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=10)
        style(ax)
    axes[0].set_ylabel("BIC (lower = better)", color=MUTED, fontsize=9)
    fig.suptitle("BIC by number of moods (fit on 1990-2026); circled = lowest",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_moods(f: pd.DataFrame, labels: dict[int, pd.Series], path: Path) -> None:
    fig, axes = plt.subplots(len(labels), 1, figsize=(12, 2.4 * len(labels) + 0.8),
                             dpi=150, sharex=True)
    for ax, (k, lab) in zip(axes, labels.items()):
        for _, sp in ev.spells(lab).iterrows():
            if SHADE[sp.mood]:
                ax.axvspan(sp.start, sp.end + pd.Timedelta(days=1), color=SHADE[sp.mood], lw=0)
        sub = f.close.loc[lab.index[0]:]
        ax.plot(sub.index, sub, color=INK, lw=0.9)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"{k} moods: " + " / ".join(m.capitalize() for m in lab.cat.categories)
                     if hasattr(lab, "cat") else f"{k} moods", loc="left", fontsize=10.5,
                     color=INK)
        style(ax)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(4))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].set_xlim(lab.index[0], lab.index[-1])
    handles = [Patch(facecolor="white", edgecolor=GRID, label="Calm")] + [
        Patch(facecolor=SHADE[m], label=m.capitalize()) for m in ("normal", "elevated", "stressed")]
    fig.legend(handles=handles, loc="upper left", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.005, 0.965))
    fig.suptitle("STI moods on the day (walk-forward), with 2, 3 and 4 moods",
                 x=0.01, ha="left", y=0.995, fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def report(f: pd.DataFrame) -> None:
    b_all = pd.read_csv(RESULTS / "06_bic.csv")
    fut = ev.future_vol(f.log_return)
    lines = ["HOW MANY MOODS?  (chosen inputs: daily moves + 20-day volatility)", "",
             "1) BIC, fitted on 1990-2026 (lower = better; differences of 10+ are decisive)"]
    for variant, title in [(DEFAULT_VARIANT, "chosen inputs: daily moves + 20-day vol"),
                           ("returns", "for contrast: daily moves only")]:
        b = b_all[b_all.variant == variant]
        best = b.bic.min()
        lines += ["", f"   {title}",
                  f"   {'moods':>6}{'parameters':>12}{'log-likelihood':>16}{'BIC':>12}"
                  f"{'vs best':>10}"]
        for _, r in b.iterrows():
            lines.append(f"   {int(r.moods):>6}{int(r.parameters):>12}"
                         f"{r.log_likelihood:>16,.1f}{r.bic:>12,.1f}{r.bic - best:>+10,.1f}")
    lines += ["", "2) WALK-FORWARD SCORECARD (fair: every label uses only past data), "
              "scored 1993-2026", ""]
    labels = {}
    for k in [2, 3, 4]:
        probs, fits = load_probs(k)
        probs = probs.loc[SCORE_FROM:]
        lab = most_likely(probs)
        labels[k] = lab
        s = ev.mood_summary(lab, f.log_return)
        h = ev.headline(lab)
        sp = ev.spells(lab)
        crisis = ev.crisis_mask(lab.index) if hasattr(ev, "crisis_mask") else None
        lines.append(f"{k} MOODS")
        lines.append(f"  {'mood':10}{'days':>7}{'avg spell':>11}{'vol next20':>12}"
                     f"{'P(down>5%)':>12}{'mood vol range over refits':>30}")
        for mood, r in s.iterrows():
            lo, hi = fits[f"{mood}_vol"].min(), fits[f"{mood}_vol"].max()
            lines.append(f"  {mood:10}{r.share_of_days:>7.0%}{r.avg_spell_days:>9.0f} d"
                         f"{r.next20_vol:>12.0%}{r.next20_big_drop:>12.0%}"
                         f"{f'{lo:.0%} - {hi:.0%}':>30}")
        lines.append(f"  stressed on crisis days {h['stressed_in_crises']:.0%} | other days "
                     f"{h['stressed_outside_crises']:.0%} | {h['mood_changes_per_year']:.1f} "
                     f"changes/yr | {(sp.days <= 2).mean():.0%} of spells 1-2 days | "
                     f"risk ranking {ev.rank_corr(ev.risk_score(probs, fits), fut):.2f}")
        if k == 4 and crisis is not None:
            top2 = lab.isin(["elevated", "stressed"])
            lines.append(f"  elevated OR stressed: crisis days {top2[crisis].mean():.0%}, "
                         f"other days {top2[~crisis].mean():.0%}")
        lines.append(f"  latest ({probs.index[-1].date()}): " + ", ".join(
            f"{m} {probs.iloc[-1][m]:.0%}" for m in probs.columns))
        lines.append("")
    lines.append(f"REFERENCE: plain 20-day volatility as risk score: "
                 f"{ev.rank_corr(f.vol_20d.loc[SCORE_FROM:], fut):.2f}")
    (REPORTS / "06_report.txt").write_text("\n".join(lines), encoding="utf-8")
    for k, lab in labels.items():
        labels[k] = pd.Categorical(lab, categories=[m for m in ev.MOOD_ORDER if m in set(lab)])
        labels[k] = pd.Series(labels[k], index=lab.index)
    plot_bic(b_all, REPORTS / "06_bic.png")
    plot_moods(f, labels, REPORTS / "06_n_moods.png")
    print("\n".join(lines))


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    f = build_features(load_prices("^STI"))
    if "--report" not in sys.argv:
        compute(f)
    report(f)


if __name__ == "__main__":
    main()
