# Tether Regimes

**Detects the Singapore market's "mood" (calm, normal or stressed) from daily Straits Times Index price behaviour, using a Hidden Markov Model tested walk-forward so that no result uses future data.**

> Educational project. It describes the market's mood; it does not predict prices and is not investment advice.

**Today's mood, updated every weekday evening: [pinkfont.github.io/Tether-Regimes](https://pinkfont.github.io/Tether-Regimes/)**, and sent to Telegram.

![The STI's mood on the day, 1993-2026](reports/07_regimes.png)

*Every coloured day above is the mood the tool would have shown **on that day**, using only data available at the time.*

---

## In 30 seconds

- **What it does:** every evening it reads the STI's daily moves and how bumpy the last month has been, and labels the market **calm**, **normal** or **stressed**, with how clearly the data fits.
- **How:** a 3-state Hidden Markov Model that finds the moods by itself, refitted every month on past data only and updated one day at a time.
- **Honest test:** 34 years (1993–2026), judged against a simple two-cut-off rule and an answer key of known crises, with a control period where the right answer is "not stressed".
- **Main findings:**
  - The model calls **71%** of known crisis days stressed (the simple rule: 63%), flags the **COVID crash in 6 trading days** (the rule: 12) and changes mood **8.8 times a year** (the rule: 13.8).
  - A version that only saw daily moves looked smooth in hindsight (5 mood changes a year) but flickered **22 times a year** when run honestly. Hindsight is the trap this project is built to avoid.
  - The mood does **not** forecast next month's risk better than the plain 20-day volatility number (0.60 vs 0.66 rank correlation), and it says **nothing about direction**. It is a stable, readable label, so the tool always shows the volatility number next to it.
  - Run untouched on the **US S&P 500**, the same method found nearly identical moods (calm ~9%, normal ~15%, stressed ~29% volatility a year) and called 87% of US crisis days stressed. Stress tends to start in the US, but there is no reliable multi-day early warning for Singapore.

**A daily summary looks like this:**

```
Tether Regimes - STI - Wed 02 Dec 2026

Mood: NORMAL (very clear, 100%)
In this mood for 17 trading days (it usually lasts ~18).

STI 4,972.75 (-0.52% today), 14.3% below its 1-year high.
Bumpiness: 15.2% a year - higher than 66% of days since 1988.

After a normal day: 94.5% chance still normal tomorrow (3.6% calm, 1.9% stressed).
In past normal spells, the next 20 days were 13%-a-year bumpy and ended >5% lower 11% of the time.

Describes the market's mood; it does not predict prices. Educational use only.
```

---

## Why market moods matter

Markets don't behave the same way all the time. Most days are small, tidy moves; then a crisis arrives and daily swings of 3–5% become normal for weeks. Strategies and risk limits that work in calm markets can break in stressed ones. Nobody announces "we are now in a storm", though. You only see the effects, so the mood has to be inferred from behaviour.

---

## How it works

### 1. Data
Daily closes of the Straits Times Index (`^STI`) from Yahoo Finance, December 1987 to today: 9,730 trading days covering the 1990 Gulf War, the 1997 Asian Financial Crisis, the dot-com bust, SARS, the GFC, COVID and the 2025 tariff shock. The data was checked before use: holidays are blank rather than filled in, there are no gaps longer than 7 days, and known closes match (e.g. the COVID low of 2,233.48 on 23 Mar 2020).

### 2. Three daily readings
| Reading | Plain English | Formula |
|---|---|---|
| Daily move | How much the STI moved today | r = ln(close today ÷ close yesterday) |
| Bumpiness | How spread out the last 20 days' moves were, as a yearly figure | standard deviation of the last 20 r's × √252 |
| Drawdown | How far below the past year's high | close ÷ highest close in 252 days − 1 |

All three use only today and earlier. 20-day volatility separates the moods best (median **24.6%** a year during known crises vs **11.8%** otherwise). Drawdown measures damage rather than turbulence and stays deep for months after a storm passes, so it is shown in reports but not fed to the model.

### 3. The Hidden Markov Model
The mood is **hidden**; we only see its behaviour. The model learns three things by itself:

- **What each mood looks like:** a bell curve of daily behaviour per mood. A −3% day is about 5 typical swings out for a calm market (nearly impossible) but about 1 for a stressed market (ordinary), so it shifts belief towards stressed.
- **How sticky each mood is:** a transition table P(tomorrow's mood | today's mood). The model found that the market almost never jumps straight from calm to stressed or back. It changes one step at a time, through normal.
- **The fit:** Baum–Welch (Expectation–Maximisation), written from scratch in numpy (`src/tether/hmm.py`) and tested to give the same results as the hmmlearn library to within rounding. Start from a guess, label the days, re-draw the bell curves and table, repeat until nothing improves. It is run from several random starting guesses (plus last month's answer in the monthly refits) and keeps the best. On the full 1990–2026 data, all 20 random starts land on the same answer.

![The three moods the model learned](reports/04_hmm_moods.png)

Inputs: daily move + log of 20-day volatility. After every fit the moods are sorted by volatility, so "stressed" always means the same thing (this avoids "label switching").

### 4. Labelling each day without peeking: the forward filter
Each evening, two steps (Bayes' rule):
1. **Predict:** push yesterday's beliefs through the stickiness table. prior(j) = Σᵢ belief_yesterday(i) × A[i→j]
2. **Update:** weigh by how believable today's behaviour is in each mood, then rescale to 100%. belief_today(j) ∝ prior(j) × f(today | j)

This only ever uses past and present data. It is checked against hmmlearn's own maths (they match to 13 decimal places) and by tests.

### 5. Walk-forward refitting
The model first learns from 1988–1992. From 1993 on it is **refitted at every month end on all data up to that day**, and the next month is labelled with that model: 408 refits. The live daily job does exactly the same thing, so the history above is what the tool would really have shown.

---

## Results (Singapore, 1993–2026, every label as known on the day)

### Against a simple rule
The baseline rule: stressed if 20-day volatility is above the 80th percentile of all earlier days, calm if below the 33rd, normal otherwise (cut-offs fixed in advance, never tuned).

| | Baseline rule | HMM: daily moves only | **HMM: moves + 20-day vol (chosen)** |
|---|---|---|---|
| Crisis days called stressed | 63% | 25% | **71%** |
| Stressed on other days | **9%** | 3% | 18% |
| Mood changes per year | 13.8 | 22.3 | **8.8** |
| Spells lasting only 1–2 days | 28% | 45% | **13%** |
| Ranks next month's risk (0–1)* | 0.58 | 0.59 | 0.60 |

\* Spearman rank correlation between the model's risk score and the next 20 days' actual volatility. Plain 20-day volatility on its own scores **0.66**.

Most of the chosen model's "stressed on other days" fall in 1999–2002 and 2007–09. Those were genuinely turbulent periods missing from my rough answer key: their median volatility is 23%, double the normal 11%.

### Crisis by crisis
| Window | Baseline: days stressed / days to flag | **HMM: days stressed / days to flag** |
|---|---|---|
| Asian Financial Crisis (1997–98) | 80% / 33 | **87% / 33** |
| Dot-com bust / 9-11 (2001) | 36% / 20 | **42% / 17** |
| SARS (2003) | 19% / 20 | **52% / 17** |
| Global Financial Crisis (2008–09) | 97% / 5 | **97% / 4** |
| Euro debt / US downgrade (2011) | 86% / 8 | **92% / 5** |
| China devaluation (2015–16) | 25% / 16 | **35% / 13** |
| COVID crash (2020) | 76% / 12 | **80% / 6** |
| Tariff shock (2025) | 85% / 3 | 85% / 3 |
| *Control: 2022 US rate-hike selloff (STI held up)* | 0% | 5% |

![COVID as each method would have called it on the day](reports/05_covid_compare.png)

### The moods, and how long they last
| Mood | Share of days | Usually lasts | Bumpiness while in it | Avg return while in it (a year) | Bumpiness of next 20 days | Next 20 days end >5% lower |
|---|---|---|---|---|---|---|
| Calm | 45% | ~40 trading days | 10% | +7% | 10% | 8% |
| Normal | 31% | ~18 trading days | 15% | +1% | 13% | 11% |
| Stressed | 24% | ~37 trading days | 30% | +0% | 22% | 20% |

**Tomorrow's mood, given today's** (how often it actually happened):

| Today ↓ / Tomorrow → | Calm | Normal | Stressed |
|---|---|---|---|
| **Calm** | 97.5% | 2.4% | 0.1% |
| **Normal** | 3.6% | 94.5% | 1.9% |
| **Stressed** | 0.0% | 2.7% | 97.3% |

In 34 years, a stressed day was never followed directly by a calm one.

### How many moods?
- **BIC** (Bayesian Information Criterion = −2 × log-likelihood + parameters × ln(days); lower is better) could not choose for these inputs. It kept improving all the way to 6 moods, because 20-day volatility moves smoothly and extra moods just slice it finer. With daily moves alone, BIC picks 4, with 3 close behind.
- So the choice was made on the walk-forward test. **2 moods** was too blunt (nearly a third of days "stressed"). **4 moods** ranked risk slightly better (0.63) but changed mood 12 times a year. **3 moods** was the best balance for a daily message.

![BIC by number of moods](reports/06_bic.png)

---

## Same method, US market (S&P 500), nothing re-tuned

![STI and S&P 500 moods side by side](reports/08_sti_vs_us.png)

- **Does it work on a market it was never designed on?** Yes. It called **87%** of US crisis days stressed (GFC, Russia/LTCM, the 2002 bottom and the 2025 tariff shock at 100%, COVID at 96%), flagged COVID within **2 trading days**, and called **0%** of the record-calm 2017 control year stressed. It is less strict: 27% of other days were stressed, mostly the choppy 1997–2003 period.
- **Same moods in both markets:** calm ~9%, normal ~14–15%, stressed ~29% volatility a year, found independently.
- **Do storms spread?**
  - When the US is stressed, the STI is stressed 55% of the time (8% when the US is not).
  - When a Singapore stress episode began, the US was already stressed 56% of the time, against a normal rate of 34%. The reverse is weaker: 29% vs 24%.
  - So stress tends to start in the US. **But** the day-by-day link is flat (below): the two markets switch mood at about the same time, so there is no reliable "Singapore follows in X days" signal.

![Who goes first](reports/08_who_goes_first.png)

The US is a day behind in time zones (a US close is known in Singapore the next morning), and the comparison accounts for that.

---

## Honesty checks built in

- **Walk-forward refits + filtered probabilities:** no label uses future data.
- **Tests (`tests/`):** features, the baseline, the forward filter and the daily update are each checked to give the same answer for past days when future data is added. The daily update gives exactly the same result run day by day as run in one go, and never rewrites past days.
- **Unfinished days are dropped:** Yahoo's "today" row is a live price until the market closes, so it is ignored until 5:30pm Singapore time (4:30pm New York time).
- **A dumb baseline to beat,** with cut-offs fixed in advance.
- **An answer key with a control period,** where "not stressed" is the correct answer.
- **The hindsight version is shown next to the honest one**, so the gap is visible.

---

## Limitations

- **Description, not prediction.** The mood says how turbulent the market is, not which way it will go. Next-20-day returns are about the same in every mood.
- **The plain volatility number ranks future risk better** than the mood does. The mood's value is being stable and readable.
- **It is late by design.** It needs a few big days before it is sure (6 trading days for COVID), and stays stressed for a while after things settle.
- **Some flicker remains.** For example, a 2-day "stressed" blip on 8–9 October 2026 after one large drop.
- **Rallies count as stress.** Big up-moves are turbulent too (e.g. the November 2020 vaccine rally).
- **Confidence is near all-or-nothing.** The model's probabilities sit close to 0% or 100%, so they are shown as words ("very clear", "fairly clear", "mixed signals"), not as true odds.
- **Bell-curve assumption.** Real markets have fatter tails than a normal distribution, which is partly why BIC keeps wanting more moods.
- **The answer key is hand-made and approximate.** Several real stress periods (Oct 1989, early 2000, Aug 2007) are not in it.
- **Data:** Yahoo Finance via `yfinance` is free but unofficial and can change. The STI is a price index (dividends not included), which does not affect volatility. Two Chinese New Year holidays in 2006 carry a copied price; that is 2 days out of 9,730.

---

## What I learned

- **Hindsight is very convincing and very wrong.** The same model looked smooth when it could see the future (5 mood changes a year) and flickered more than four times as much (22 a year) when it couldn't. Every result in a backtest needs the question "could I have known this on the day?"
- **Beat something simple first.** The two-line volatility rule was a tougher benchmark than expected, and the HMM only won on some measures.
- **A model can be useful without forecasting anything.** Turning numbers into a stable mood with "this usually lasts about X days" is useful for communication, even though it isn't a better risk forecast.
- **Risk is predictable, direction isn't.** Stormy months tend to follow stormy months, but the mood says nothing about whether prices go up or down next.
- **Test on data you didn't design on.** Running the method untouched on the US market was the strongest evidence that it wasn't secretly tuned to Singapore.

---

## Project structure

```
src/tether/
  data.py         download, cache and quality-check prices
  features.py     daily move, 20-day volatility, drawdown
  baseline.py     the simple two-cut-off rule
  hmm.py          the Gaussian HMM itself: forward-backward + Baum-Welch, from scratch
  model.py        fitting from several starts, mood sorting, BIC
  walkforward.py  forward filter + monthly walk-forward refits
  evaluate.py     the shared scorecard (crises, flicker, risk ranking)
  crises.py       answer keys for the STI and S&P 500 (with controls)
  live.py         daily update, saved state, plain-English summary
  daily.py        the evening job's rules (send once, notices, logging)
  notify.py       Telegram messages and the .env settings file
  site.py         the web page (HTML/CSS/JS, built from the mood history)
  publish.py      uploads the page to the gh-pages branch
  charts.py       shared matplotlib chart drawing
scripts/          00_download ... 08_us_compare: each step, with its report
                  daily_alert.py, telegram_setup.py, schedule_windows.ps1: the bot
                  build_site.py: preview or manually publish the web page
reports/          charts and text reports from each step
results/          walk-forward results and the live state (history.csv, model_state.json)
tests/            no-lookahead and other checks
```

## Running it

```
python -m pip install -r requirements-dev.txt
python scripts/00_download.py      # fetch STI and S&P 500 prices into data/
python scripts/07_results.py       # update today's mood, summary and charts
python scripts/daily_alert.py --dry-run   # what tonight's Telegram message would say
python -m pytest                   # run the tests
```

Scripts `01`–`06` and `08` reproduce each research step. `05`, `06` and `08` run the full 34-year walk-forward (hundreds of monthly refits) and take around an hour each.

## Telegram bot (daily message)

Every weekday after SGX closes, the evening job downloads the latest prices, updates the mood and sends the summary to Telegram. Mood changes are highlighted. Each trading day is sent once, and a missed evening is caught up the next time the computer is on. If Yahoo fails or there is no new close (SGX holiday), it sends a short notice instead of a stale or wrong mood.

Setup (Windows):
1. Create a bot with [@BotFather](https://t.me/BotFather), open it, press Start and send it any message.
2. Copy `.env.example` to `.env` and paste your token after `TELEGRAM_BOT_TOKEN=`. `.env` is ignored by Git.
3. `python scripts/telegram_setup.py` finds your chat ID, saves it to `.env` and sends a test message.
4. `python scripts/daily_alert.py --test` sends the latest summary now.
5. `powershell -ExecutionPolicy Bypass -File .\scripts\schedule_windows.ps1` runs it at 6:30pm Mon-Fri via Task Scheduler (missed runs happen when the computer is next on).

`scripts/daily_alert.py` is plain Python, so on a Linux server the same job runs from one `cron` line. Everything it does is logged to `logs/daily_alert.log`.

## Web page

After each new trading day, the evening job also rebuilds a one-page site and uploads it to the `gh-pages` branch, which GitHub Pages serves at [pinkfont.github.io/Tether-Regimes](https://pinkfont.github.io/Tether-Regimes/). It shows today's mood, a 12-month mood ribbon, what usually comes next, an interactive 12-month chart (hover or use the arrow keys), the 34-year history and the mood tables. The `gh-pages` branch is replaced each time with a single commit, so `main` stays clean. `python scripts/build_site.py` builds a local preview in `site/`.

## Roadmap

- Optional: a Rust version of the daily runner
- Link with [Straits Gauge](https://github.com/pinkfont/straits-gauge): do DBS, OCBC and UOB start moving together when the market turns stressed?

## Licence

Code and write-up: [MIT](LICENSE).

## Data and disclaimer

Price data from Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance), for personal and educational use. Raw price files are not included in this repository. This project is for learning only and is not financial advice.
