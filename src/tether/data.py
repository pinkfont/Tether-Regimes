"""Getting daily prices, caching them, and checking they can be trusted.

Plain-English summary
---------------------
* `download_prices` asks Yahoo Finance (via the `yfinance` library) for a
  ticker's full daily history and saves it to `data/<ticker>.csv` so we don't
  re-download every run.
* `load_prices` reads that saved file and cleans it: drops empty rows and
  duplicate dates, and sorts by date.
* `quality_report` answers "can we trust this?": date range, trading days per
  year, and suspicious stretches where the price didn't move at all (often a
  sign the data source filled holidays/gaps by copying yesterday's price).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# Default market: the Straits Times Index. "^STI" is the index itself
# (history back to 1987); "ES3.SI" is the tradable SPDR STI ETF (history on
# Yahoo only from 2008). For mood detection the index is the better choice
# because it covers more crises.
DEFAULT_TICKER = "^STI"


def _cache_path(ticker: str) -> Path:
    safe = ticker.replace("^", "").replace(".", "_").lower()
    return DATA_DIR / f"{safe}.csv"


# When each market's day is over (local time), so today's row can be trusted.
# Before this, Yahoo's "today" row is a live, unfinished price.
MARKET_CLOSE = {
    "^STI": ("Asia/Singapore", "17:30"),
    "ES3.SI": ("Asia/Singapore", "17:30"),
    "^GSPC": ("America/New_York", "16:30"),
    "SPY": ("America/New_York", "16:30"),
}


def drop_unfinished_today(df: pd.DataFrame, ticker: str,
                          now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Remove a row dated 'today' (exchange time) if that market hasn't closed yet."""
    tz, close_time = MARKET_CLOSE.get(ticker, ("Asia/Singapore", "17:30"))
    now = (now or pd.Timestamp.now(tz="UTC")).tz_convert(tz)
    today = now.normalize().tz_localize(None)
    if now.strftime("%H:%M") < close_time:
        df = df[pd.to_datetime(df["date"]) < today]
    return df


def download_prices(ticker: str = DEFAULT_TICKER) -> Path:
    """Download full daily history from Yahoo and save it to data/."""
    import yfinance as yf  # imported here so the rest works without it

    df = yf.download(ticker, period="max", interval="1d",
                     auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):  # newer yfinance versions
        df.columns = df.columns.get_level_values(0)
    out = pd.DataFrame({
        "date": df.index.strftime("%Y-%m-%d"),
        "close": df["Close"].to_numpy(),
    })
    out = drop_unfinished_today(out.dropna(), ticker)
    DATA_DIR.mkdir(exist_ok=True)
    path = _cache_path(ticker)
    out.to_csv(path, index=False)
    return path


def import_combined_csv(path: Path) -> dict[str, int]:
    """Split a 'ticker,date,close' file (e.g. saved from the browser) into the
    per-ticker cache files in data/. Returns rows saved per ticker."""
    raw = pd.read_csv(path)
    saved = {}
    for ticker, part in raw.groupby("ticker"):
        part = drop_unfinished_today(part[["date", "close"]].dropna(), ticker)
        part.sort_values("date").to_csv(_cache_path(ticker), index=False)
        saved[ticker] = len(part)
    return saved


def load_prices(ticker: str = DEFAULT_TICKER, path: Path | None = None) -> pd.Series:
    """Return a clean Series of daily closing prices indexed by date."""
    path = path or _cache_path(ticker)
    raw = pd.read_csv(path, dtype={"date": str})
    raw["date"] = pd.to_datetime(raw["date"], format="mixed")
    s = (raw.dropna(subset=["close"])
            .drop_duplicates(subset="date", keep="last")
            .set_index("date")["close"]
            .sort_index())
    s = s[s > 0]
    s.name = ticker
    return s


def stale_runs(prices: pd.Series, min_len: int = 3) -> pd.DataFrame:
    """Find stretches of >= min_len identical closes in a row.

    One unchanged day happens. Several in a row on a whole stock index almost
    never does, so long runs point to filled-in (fake) data, e.g. a holiday
    given the previous day's price.
    """
    same = prices.diff().eq(0)          # True on a day equal to the day before
    groups = (same != same.shift()).cumsum()
    rows = []
    for _, block in prices[same].groupby(groups[same]):
        n_closes = len(block) + 1       # k unchanged days = k+1 identical closes
        if n_closes >= min_len:
            first = prices.index[prices.index.get_loc(block.index[0]) - 1]
            rows.append({"start": first.date(), "end": block.index[-1].date(),
                         "identical_closes": n_closes})
    return pd.DataFrame(rows)


def quality_report(prices: pd.Series) -> dict:
    """Summarise how trustworthy a price series looks."""
    rets = np.log(prices).diff().dropna()
    flat_days = int(prices.diff().eq(0).sum())
    per_year = prices.groupby(prices.index.year).size()
    zero_share = rets.eq(0).groupby(rets.index.year).mean().round(3)
    biggest = rets.abs().sort_values(ascending=False).head(10)
    return {
        "first_date": prices.index[0].date(),
        "last_date": prices.index[-1].date(),
        "rows": len(prices),
        "days_per_year": per_year,
        "flat_day_share_per_year": zero_share,
        "stale_runs": stale_runs(prices),
        "flat_days": flat_days,
        "biggest_moves": rets.loc[biggest.index].sort_index(),
    }
