"""Build the public web page (GitHub Pages) from the live mood history.

build_site() writes a self-contained folder:
  index.html    the page (data for the last 12 months is embedded in it)
  regimes.png   the 1993-today mood chart
  .nojekyll     tells GitHub Pages to serve the files as they are
Only the last 12 months of STI closes appear on the page; the long history is
shown as a picture, not as data.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from string import Template

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from tether import live
from tether.charts import plot_regimes
from tether.model import most_likely

REPO_URL = "https://github.com/pinkfont/Tether-Regimes"
MOOD_COLOURS = {"calm": "#ffffff", "normal": "#cce3fd", "stressed": "#519ced"}


def _pct(x: float, digits: int = 0) -> str:
    return f"{x:.{digits}%}"


def page_data(features: pd.DataFrame, hist: pd.DataFrame) -> dict:
    """Everything the page shows, as plain numbers and strings."""
    r = live.current_regime(features, hist)
    labels = most_likely(hist)
    start = r.date - pd.DateOffset(years=1)
    window = labels.loc[start:]
    f = features.loc[window.index]
    series = [{"d": d.strftime("%Y-%m-%d"), "c": round(float(c), 2),
               "v": round(float(v) * 100, 1), "m": m}
              for d, c, v, m in zip(f.index, f.close, f.vol_20d, window)]
    row = r.mood_table.loc[r.mood]
    odds = r.transitions.loc[r.mood]
    table = [{"mood": m, "share": _pct(x.share_of_days), "lasts": f"~{x.avg_spell_days:.0f}",
              "vol": _pct(x.same_day_vol), "next_vol": _pct(x.next20_vol),
              "drop": _pct(x.next20_big_drop)} for m, x in r.mood_table.iterrows()]
    trans = [{"from": a, **{b: _pct(r.transitions.loc[a, b], 1) for b in r.transitions.columns}}
             for a in r.transitions.index]
    return {
        "date": r.date.strftime("%a %d %b %Y"),
        "date_iso": r.date.strftime("%Y-%m-%d"),
        "mood": r.mood,
        "clarity": r.clarity,
        "prob": _pct(r.probs[r.mood]),
        "days_in_mood": r.days_in_mood,
        "usual_days": f"{row.avg_spell_days:.0f}",
        "changed": bool(r.changed_today),
        "previous": r.previous_mood,
        "close": f"{r.close:,.2f}",
        "move": f"{np.expm1(r.daily_move):+.2%}",
        "drawdown": _pct(-r.drawdown_1y, 1),
        "vol": _pct(r.vol_20d, 1),
        "vol_rank": _pct(r.vol_rank),
        "next_vol": _pct(row.next20_vol),
        "next_drop": _pct(row.next20_big_drop),
        "odds": [{"mood": m, "p": float(p), "label": _pct(p, 1)} for m, p in odds.items()],
        "series": series,
        "table": table,
        "trans": trans,
        "moods": list(r.transitions.columns),
        "first_year": labels.index[0].strftime("%Y"),
    }


def build_site(features: pd.DataFrame, hist: pd.DataFrame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = page_data(features, hist)
    labels = most_likely(hist)
    plot_regimes(features, labels, out_dir / "regimes.png",
                 f"The STI's mood on the day, {labels.index[0]:%Y}-{labels.index[-1]:%Y}",
                 True, "%Y", mdates.YearLocator(4))
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    page = PAGE.substitute(
        title=f"Tether Regimes: the STI is {data['mood']}",
        mood=html.escape(data["mood"]),
        mood_cap=html.escape(data["mood"].capitalize()),
        mood_colour=MOOD_COLOURS[data["mood"]],
        date=data["date"],
        repo=REPO_URL,
        first_year=data["first_year"],
        data_json=json.dumps(data, separators=(",", ":")).replace("</", "<\\/"),
    )
    path = out_dir / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


PAGE = Template(r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$title</title>
<meta name="description" content="The Singapore market's mood (calm, normal or stressed), updated each evening after SGX closes. Educational project.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,700;12..96,800&display=swap" rel="stylesheet">
<style>
  :root {
    --paper: #f6f8fa; --ink: #13233a; --muted: #5a6a7e; --rule: #d5dde6;
    --calm: #ffffff; --normal: #cce3fd; --stressed: #519ced; --deep: #0e3d7e;
    --display: "Bricolage Grotesque", "Segoe UI", system-ui, sans-serif;
    --body: "Atkinson Hyperlegible", "Segoe UI", system-ui, sans-serif;
  }
  * { box-sizing: border-box; }
  html { background: var(--paper); color: var(--ink); }
  body { margin: 0; font: 17px/1.55 var(--body); }
  main { max-width: 46rem; margin: 0 auto; padding: 2.5rem 1.25rem 4rem; }
  a { color: var(--deep); text-underline-offset: 0.15em; }
  a:focus-visible, [tabindex]:focus-visible, summary:focus-visible {
    outline: 3px solid var(--stressed); outline-offset: 3px; border-radius: 2px; }

  .masthead { display: flex; justify-content: space-between; align-items: baseline;
    gap: 1rem; flex-wrap: wrap; color: var(--muted); font-size: 0.95rem; }
  .wordmark { font: 700 1.05rem/1 var(--display); color: var(--ink); letter-spacing: -0.01em; }

  .hero { margin-top: 3.5rem; }
  .hero-lede { margin: 0; color: var(--muted); font-size: 1.05rem; }
  .mood-word { display: flex; align-items: center; gap: 0.18em; margin: 0.1rem 0 0;
    font: 800 clamp(4.5rem, 17vw, 8.5rem)/0.95 var(--display); letter-spacing: -0.045em; }
  .mood-word .swatch { width: 0.42em; height: 0.42em; border-radius: 50%;
    background: $mood_colour; border: 2px solid var(--ink); flex: none; margin-top: 0.08em; }
  .mood-sub { margin: 0.6rem 0 0; font-size: 1.15rem; max-width: 36rem; }
  .change { display: inline-block; margin-top: 1rem; padding: 0.25rem 0.6rem;
    background: var(--ink); color: var(--paper); font-weight: 700; border-radius: 3px; }

  .ribbon-wrap { margin-top: 2.2rem; }
  .ribbon { display: flex; height: 2.4rem; border: 1px solid var(--ink); border-radius: 2px;
    overflow: hidden; }
  .ribbon span { flex: 1 1 0; }
  .ribbon-axis { display: flex; justify-content: space-between; margin-top: 0.35rem;
    color: var(--muted); font-size: 0.85rem; }
  .key { display: flex; gap: 1.2rem; flex-wrap: wrap; margin-top: 0.6rem; font-size: 0.9rem;
    color: var(--muted); }
  .key i { display: inline-block; width: 0.85rem; height: 0.85rem; margin-right: 0.35rem;
    vertical-align: -0.1rem; border: 1px solid var(--ink); border-radius: 2px; }

  .facts { margin: 2.2rem 0 0; padding: 0; list-style: none; }
  .facts li { padding: 0.55rem 0; border-top: 1px solid var(--rule); }
  .facts li:last-child { border-bottom: 1px solid var(--rule); }
  .facts b { font-weight: 700; }

  h2 { font: 700 1.6rem/1.15 var(--display); letter-spacing: -0.02em; margin: 3.5rem 0 0.75rem; }
  p { margin: 0.6rem 0; }
  .muted { color: var(--muted); }

  .odds-bar { display: flex; height: 1.1rem; margin-top: 1rem; border: 1px solid var(--ink);
    border-radius: 2px; overflow: hidden; }
  .odds-list { display: flex; flex-wrap: wrap; gap: 0.3rem 1.4rem; margin: 0.5rem 0 0;
    padding: 0; list-style: none; font-size: 0.95rem; }

  .chart { position: relative; margin-top: 1rem; }
  .chart svg { display: block; width: 100%; height: auto; touch-action: none; }
  .chart svg:focus { outline: none; }
  .chart svg:focus-visible { outline: 3px solid var(--stressed); outline-offset: 4px; }
  .tip { position: absolute; top: 0; pointer-events: none; background: var(--ink);
    color: var(--paper); padding: 0.4rem 0.6rem; border-radius: 3px; font-size: 0.85rem;
    line-height: 1.35; white-space: nowrap; opacity: 0; }
  .tip.on { opacity: 1; }
  .hint { font-size: 0.85rem; color: var(--muted); margin-top: 0.4rem; }

  figure { margin: 1rem 0 0; }
  figure img { width: 100%; height: auto; border: 1px solid var(--rule); background: #fff; }
  figcaption { font-size: 0.9rem; color: var(--muted); margin-top: 0.4rem; }

  .scroll { overflow-x: auto; }
  table { border-collapse: collapse; width: 100%; margin-top: 0.8rem; font-size: 0.95rem; }
  th, td { text-align: right; padding: 0.45rem 0.6rem; border-bottom: 1px solid var(--rule); }
  th:first-child, td:first-child { text-align: left; }
  thead th { font-weight: 700; border-bottom: 2px solid var(--ink); vertical-align: bottom; }
  td i { display: inline-block; width: 0.75rem; height: 0.75rem; margin-right: 0.4rem;
    border: 1px solid var(--ink); border-radius: 2px; vertical-align: -0.05rem; }

  ul.plain { padding-left: 1.1rem; }
  ul.plain li { margin: 0.35rem 0; }
  footer { margin-top: 4rem; padding-top: 1.2rem; border-top: 2px solid var(--ink);
    font-size: 0.9rem; color: var(--muted); }

  @media (prefers-reduced-motion: no-preference) {
    .ribbon span { animation: grow 0.9s ease-out both; transform-origin: left; }
    @keyframes grow { from { opacity: 0; } to { opacity: 1; } }
  }
</style>
</head>
<body>
<main>
  <header class="masthead">
    <span class="wordmark">Tether Regimes</span>
    <span>Straits Times Index, as of $date</span>
  </header>

  <section class="hero" aria-labelledby="mood-now">
    <p class="hero-lede">The Singapore market's mood is</p>
    <h1 class="mood-word" id="mood-now"><span>$mood_cap</span><span class="swatch" aria-hidden="true"></span></h1>
    <p class="mood-sub" id="mood-sub"></p>
    <div id="change"></div>

    <div class="ribbon-wrap">
      <div class="ribbon" id="ribbon" role="img"></div>
      <div class="ribbon-axis" id="ribbon-axis"></div>
      <div class="key" aria-hidden="true">
        <span><i style="background:var(--calm)"></i>Calm</span>
        <span><i style="background:var(--normal)"></i>Normal</span>
        <span><i style="background:var(--stressed)"></i>Stressed</span>
      </div>
    </div>

    <ul class="facts" id="facts"></ul>
  </section>

  <section aria-labelledby="tomorrow">
    <h2 id="tomorrow">What usually comes next</h2>
    <p id="next-text"></p>
    <div class="odds-bar" id="odds-bar" aria-hidden="true"></div>
    <ul class="odds-list" id="odds-list"></ul>
    <p class="muted">These describe how bumpy things tend to get, not which way prices go. In every mood, the next month's average return is about the same.</p>
  </section>

  <section aria-labelledby="year">
    <h2 id="year">The last 12 months</h2>
    <p>The STI's daily close, shaded by the mood the model gave each day at the time. The lower line is bumpiness: how much prices swung over the previous 20 trading days, as a yearly figure.</p>
    <div class="chart" id="chart">
      <svg id="chart-svg" viewBox="0 0 720 380" tabindex="0" role="img"></svg>
      <div class="tip" id="tip" role="status" aria-live="polite"></div>
    </div>
    <p class="hint">Hover or drag across the chart to read any day. With a keyboard, focus the chart and use the arrow keys.</p>
  </section>

  <section aria-labelledby="history">
    <h2 id="history">Every day since $first_year</h2>
    <p>Each day is coloured with the mood the model would have shown on that day, using only data available then. It is refitted every month and never looks ahead.</p>
    <figure>
      <img src="regimes.png" alt="Straits Times Index from $first_year to today with each day shaded calm, normal or stressed, and 20-day volatility below." loading="lazy" width="1800" height="975">
      <figcaption>Stressed periods line up with the Asian Financial Crisis, the dot-com bust, SARS, the 2008 crisis, the 2011 euro scare, COVID and the 2025 tariff shock.</figcaption>
    </figure>
    <div class="scroll">
      <table id="mood-table">
        <thead><tr><th scope="col">Mood</th><th scope="col">Share of days</th><th scope="col">Usually lasts (trading days)</th><th scope="col">Bumpiness while in it</th><th scope="col">Bumpiness of the next 20 days</th><th scope="col">Next 20 days end &gt;5% lower</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="scroll">
      <table id="trans-table">
        <caption class="muted" style="caption-side:bottom;text-align:left;padding-top:0.5rem">How often each mood was followed by each mood the next trading day.</caption>
        <thead></thead><tbody></tbody>
      </table>
    </div>
  </section>

  <section aria-labelledby="how">
    <h2 id="how">How to read this</h2>
    <p>The model watches two things every day: how much the STI moved, and how bumpy the past 20 days were. It has learned three moods from 39 years of data, each with its own typical size of move, and how sticky each mood is. Each evening it updates its belief about today's mood from yesterday's belief and today's behaviour.</p>
    <ul class="plain">
      <li>It describes the market. It does not predict prices or tell you to buy or sell.</li>
      <li>It reacts after the fact: a crash needs a few big days before the mood turns stressed.</li>
      <li>Big rallies count as stressed too, because they are just as bumpy.</li>
      <li>"Very clear" means the data fits one mood far better than the others. The model's confidence runs close to all-or-nothing, so treat it as a description, not as odds.</li>
      <li>For ranking how risky the next month will be, the plain bumpiness number above does slightly better than the mood itself.</li>
    </ul>
    <p>The method, the honest backtest and its limitations are in the <a href="$repo">project write-up on GitHub</a>.</p>
  </section>

  <footer>
    <p>Updated after SGX closed on $date. It refreshes each weekday evening; if this date is old, the computer that runs it was off.</p>
    <p>Educational project. Not investment advice. Prices from Yahoo Finance.</p>
  </footer>
</main>

<script id="data" type="application/json">$data_json</script>
<script>
(function () {
  "use strict";
  var D = JSON.parse(document.getElementById("data").textContent);
  var C = { calm: "#ffffff", normal: "#cce3fd", stressed: "#519ced" };
  var cap = function (s) { return s.charAt(0).toUpperCase() + s.slice(1); };
  var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); };
  var fmtDate = function (iso, opts) {
    return new Date(iso + "T00:00:00").toLocaleDateString("en-SG", opts); };

  // ---- hero text
  document.getElementById("mood-sub").textContent =
    (D.clarity === "very clear" ? "Clearly " : D.clarity === "fairly clear" ? "Fairly clearly " : "Mixed signals, leaning ") +
    D.mood + " for " + D.days_in_mood + " trading day" + (D.days_in_mood === 1 ? "" : "s") +
    ". " + cap(D.mood) + " spells usually last about " + D.usual_days + ".";
  if (D.changed) {
    var ch = document.getElementById("change");
    ch.className = "change";
    ch.textContent = "Changed today from " + D.previous;
  }
  var facts = [
    "The STI closed at <b>" + D.close + "</b> on " + D.date + " (" + D.move + " on the day).",
    "It is <b>" + D.drawdown + "</b> below its highest close of the past year.",
    "Bumpiness is <b>" + D.vol + " a year</b>, higher than " + D.vol_rank + " of trading days since 1988."
  ];
  document.getElementById("facts").innerHTML = facts.map(function (f) { return "<li>" + f + "</li>"; }).join("");

  // ---- ribbon (last 12 months)
  var rib = document.getElementById("ribbon");
  var counts = { calm: 0, normal: 0, stressed: 0 };
  rib.innerHTML = D.series.map(function (p) {
    counts[p.m] += 1;
    return '<span style="background:' + C[p.m] + '" title="' + fmtDate(p.d, { day: "numeric", month: "short", year: "numeric" }) + ": " + p.m + '"></span>';
  }).join("");
  rib.setAttribute("aria-label", "Mood each trading day over the last 12 months: " +
    counts.calm + " days calm, " + counts.normal + " normal, " + counts.stressed + " stressed.");
  var first = D.series[0].d, last = D.series[D.series.length - 1].d;
  document.getElementById("ribbon-axis").innerHTML =
    "<span>" + fmtDate(first, { month: "short", year: "numeric" }) + "</span><span>" +
    fmtDate(last, { month: "short", year: "numeric" }) + "</span>";

  // ---- odds
  var stay = D.odds.filter(function (o) { return o.mood === D.mood; })[0];
  document.getElementById("next-text").textContent =
    "After a " + D.mood + " day, the next day has been " + D.mood + " " + stay.label +
    " of the time. In past " + D.mood + " spells, the following 20 trading days averaged " +
    D.next_vol + " bumpiness and ended more than 5% lower " + D.next_drop + " of the time.";
  document.getElementById("odds-bar").innerHTML = D.odds.map(function (o) {
    return '<span style="flex:' + o.p + ' 0 0;background:' + C[o.mood] + '"></span>'; }).join("");
  document.getElementById("odds-list").innerHTML = D.odds.map(function (o) {
    return "<li>" + o.label + " " + (o.mood === D.mood ? "still " : "") + o.mood + " tomorrow</li>"; }).join("");

  // ---- tables
  document.querySelector("#mood-table tbody").innerHTML = D.table.map(function (r) {
    return "<tr><th scope='row'><i style='background:" + C[r.mood] + "'></i>" + cap(r.mood) +
      "</th><td>" + r.share + "</td><td>" + r.lasts + "</td><td>" + r.vol + "</td><td>" +
      r.next_vol + "</td><td>" + r.drop + "</td></tr>"; }).join("");
  document.querySelector("#trans-table thead").innerHTML = "<tr><th scope='col'>Today, then tomorrow</th>" +
    D.moods.map(function (m) { return "<th scope='col'>" + cap(m) + "</th>"; }).join("") + "</tr>";
  document.querySelector("#trans-table tbody").innerHTML = D.trans.map(function (r) {
    return "<tr><th scope='row'>" + cap(r.from) + "</th>" +
      D.moods.map(function (m) { return "<td>" + r[m] + "</td>"; }).join("") + "</tr>"; }).join("");

  // ---- interactive chart (redrawn at the real width so labels stay readable on phones)
  var S = D.series, n = S.length;
  var svg = document.getElementById("chart-svg"), tip = document.getElementById("tip");
  var NS = "http://www.w3.org/2000/svg";
  var closes = S.map(function (p) { return p.c; }), vols = S.map(function (p) { return p.v; });
  var active = n - 1, W, L = 52, R = 10, T = 10, PH = 230, GAP = 34, VH = 80, VT = T + PH + GAP;
  var x, yc, yv, step, cur, dot;
  var el = function (name, attrs) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    svg.appendChild(e); return e; };
  var ticks = function (lo, hi, count) { var s = (hi - lo) / count, m = Math.pow(10, Math.floor(Math.log10(s)));
    var nice = [1, 2, 2.5, 5, 10].map(function (k) { return k * m; }).filter(function (k) { return k >= s; })[0];
    var out = []; for (var v = Math.ceil(lo / nice) * nice; v <= hi; v += nice) out.push(v); return out; };
  var draw = function () {
    W = Math.max(320, Math.min(720, svg.parentNode.clientWidth || 720));
    var H = VT + VH + 26;
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var cmin = Math.min.apply(null, closes), cmax = Math.max.apply(null, closes);
    var pad = (cmax - cmin) * 0.08 || 1; cmin -= pad; cmax += pad;
    var vmax = Math.max.apply(null, vols) * 1.1;
    x = function (i) { return L + (W - L - R) * (n === 1 ? 0.5 : i / (n - 1)); };
    yc = function (v) { return T + PH * (1 - (v - cmin) / (cmax - cmin)); };
    yv = function (v) { return VT + VH * (1 - v / vmax); };
    step = (W - L - R) / Math.max(n - 1, 1);
    var runStart = 0;
    for (var i = 1; i <= n; i++) {
      if (i === n || S[i].m !== S[runStart].m) {
        if (S[runStart].m !== "calm") {
          var x0 = Math.max(L, x(runStart) - step / 2), x1 = Math.min(W - R, x(i - 1) + step / 2);
          el("rect", { x: x0, y: T, width: x1 - x0, height: PH, fill: C[S[runStart].m] });
          el("rect", { x: x0, y: VT, width: x1 - x0, height: VH, fill: C[S[runStart].m] });
        }
        runStart = i;
      }
    }
    ticks(cmin, cmax, 4).forEach(function (v) {
      el("line", { x1: L, x2: W - R, y1: yc(v), y2: yc(v), stroke: "#d5dde6", "stroke-width": 1 });
      el("text", { x: L - 8, y: yc(v) + 4, "text-anchor": "end", "font-size": 12, fill: "#5a6a7e" })
        .textContent = Math.round(v).toLocaleString("en-SG"); });
    ticks(0, vmax, 2).forEach(function (v) {
      el("line", { x1: L, x2: W - R, y1: yv(v), y2: yv(v), stroke: "#d5dde6", "stroke-width": 1 });
      el("text", { x: L - 8, y: yv(v) + 4, "text-anchor": "end", "font-size": 12, fill: "#5a6a7e" })
        .textContent = Math.round(v) + "%"; });
    el("text", { x: L, y: VT - 10, "font-size": 12, fill: "#5a6a7e" }).textContent =
      W < 480 ? "Bumpiness (% a year)" : "Bumpiness (20-day volatility, % a year)";
    var every = W < 480 ? 3 : 2, lastMonth = "";
    S.forEach(function (p, i) {
      var mth = p.d.slice(0, 7), mm = +p.d.slice(5, 7);
      if (mth !== lastMonth && i > 5 && mm % every === 1 % every) {
        el("text", { x: x(i), y: VT + VH + 18, "text-anchor": "middle", "font-size": 12, fill: "#5a6a7e" })
          .textContent = fmtDate(p.d, { month: "short" }) + (mm === 1 ? " " + p.d.slice(0, 4) : "");
      }
      lastMonth = mth; });
    var path = function (vals, y) { return vals.map(function (v, i) {
      return (i ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1); }).join(""); };
    el("path", { d: path(closes, yc), fill: "none", stroke: "#13233a", "stroke-width": 2, "stroke-linejoin": "round" });
    el("path", { d: path(vols, yv), fill: "none", stroke: "#13233a", "stroke-width": 1.5, "stroke-linejoin": "round" });
    el("rect", { x: L, y: T, width: W - L - R, height: PH, fill: "none", stroke: "#13233a", "stroke-width": 1 });
    el("rect", { x: L, y: VT, width: W - L - R, height: VH, fill: "none", stroke: "#13233a", "stroke-width": 1 });
    cur = el("line", { y1: T, y2: VT + VH, stroke: "#13233a", "stroke-width": 1, "stroke-dasharray": "3 3", opacity: 0 });
    dot = el("circle", { r: 5, fill: "#13233a", stroke: "#fff", "stroke-width": 2, opacity: 0 });
  };
  svg.setAttribute("aria-label", "Line chart of the STI's daily close and bumpiness over the last 12 months, shaded by mood. " +
    "From " + S[0].c.toLocaleString("en-SG") + " to " + S[n - 1].c.toLocaleString("en-SG") + ".");
  var show = function (i) {
    active = Math.max(0, Math.min(n - 1, i));
    var p = S[active], px = x(active);
    cur.setAttribute("x1", px); cur.setAttribute("x2", px); cur.setAttribute("opacity", 1);
    dot.setAttribute("cx", px); dot.setAttribute("cy", yc(p.c)); dot.setAttribute("opacity", 1);
    tip.innerHTML = "<b>" + esc(fmtDate(p.d, { weekday: "short", day: "numeric", month: "short", year: "numeric" })) +
      "</b><br>STI " + p.c.toLocaleString("en-SG", { minimumFractionDigits: 2 }) +
      "<br>Mood: " + p.m + "<br>Bumpiness: " + p.v + "% a year";
    var box = svg.getBoundingClientRect(), scale = box.width / W;
    var left = px * scale + 12, tw = tip.offsetWidth;
    if (left + tw > box.width) left = px * scale - tw - 12;
    tip.style.left = Math.max(0, left) + "px"; tip.style.top = (T * scale + 6) + "px";
    tip.classList.add("on"); };
  var hide = function () { cur.setAttribute("opacity", 0); dot.setAttribute("opacity", 0); tip.classList.remove("on"); };
  var fromEvent = function (e) { var box = svg.getBoundingClientRect();
    return Math.round(((e.clientX - box.left) * (W / box.width) - L) / step); };
  draw();
  var resizeTimer;
  window.addEventListener("resize", function () { clearTimeout(resizeTimer); resizeTimer = setTimeout(draw, 150); });
  svg.addEventListener("pointermove", function (e) { show(fromEvent(e)); });
  svg.addEventListener("pointerdown", function (e) { show(fromEvent(e)); });
  svg.addEventListener("pointerleave", hide);
  svg.addEventListener("focus", function () { show(active); });
  svg.addEventListener("blur", hide);
  svg.addEventListener("keydown", function (e) {
    var k = { ArrowLeft: -1, ArrowRight: 1, PageUp: -20, PageDown: 20 }[e.key];
    if (k) { show(active + k); e.preventDefault(); }
    if (e.key === "Home") { show(0); e.preventDefault(); }
    if (e.key === "End") { show(n - 1); e.preventDefault(); } });
})();
</script>
</body>
</html>
""")
