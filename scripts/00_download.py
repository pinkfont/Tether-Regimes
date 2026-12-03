"""Download (or refresh) the price data from Yahoo Finance into data/.

Run from the project root:  python scripts/00_download.py
Saves data/sti.csv (Straits Times Index) and data/gspc.csv (S&P 500).
Today's row is left out until that market has closed (see data.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tether.data import download_prices, load_prices  # noqa: E402

for ticker in ["^STI", "^GSPC"]:
    path = download_prices(ticker)
    prices = load_prices(ticker)
    print(f"{ticker}: {len(prices):,} days, {prices.index[0].date()} to "
          f"{prices.index[-1].date()} -> {path.relative_to(ROOT)}")
