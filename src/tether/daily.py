"""The evening job: download -> update the mood -> decide what (if anything)
to send -> send it -> remember what was sent.

Rules
  * A new trading day's summary is sent once, never twice.
  * Weekday evening with no new close (SGX holiday or Yahoo delay): one short
    notice that day, instead of silence or a stale mood.
  * Download problems: one short warning that day, never a wrong mood.
  * Weekends with nothing new: stay quiet.
A small state file (logs/alert_state.json) remembers what was sent; logs/ is
kept off GitHub.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "logs"
STATE_FILE = LOG_DIR / "alert_state.json"
LOG_FILE = LOG_DIR / "daily_alert.log"
TZ = "Asia/Singapore"
AFTER_CLOSE = "17:30"
UNUSUAL_MOVE = 0.15   # a daily move bigger than 15% is flagged for checking


@dataclass
class Decision:
    action: str          # "summary", "no_new_close", "nothing"
    reason: str


def decide(latest_date: pd.Timestamp, state: dict, now: pd.Timestamp) -> Decision:
    """What should tonight's run send? Pure function, easy to test.

    latest_date: newest trading day in the mood history
    state:       {"last_reported": "YYYY-MM-DD", "last_notice": "YYYY-MM-DD"}
    now:         current time in Singapore (tz-aware)
    """
    last = pd.Timestamp(state["last_reported"]) if state.get("last_reported") else None
    if last is None or latest_date.normalize() > last:
        return Decision("summary", f"new trading day {latest_date.date()}")
    today = now.tz_convert(TZ)
    if (today.weekday() < 5 and today.strftime("%H:%M") >= AFTER_CLOSE
            and state.get("last_notice") != str(today.date())
            and latest_date.normalize() < today.normalize().tz_localize(None)):
        return Decision("no_new_close", f"no close for {today.date()} yet")
    return Decision("nothing", "already reported, nothing new")


def no_new_close_text(latest_date: pd.Timestamp, mood: str, now: pd.Timestamp) -> str:
    today = now.tz_convert(TZ)
    return (f"Tether Regimes - STI - {today:%a %d %b %Y}\n\n"
            f"No new STI close for today yet (SGX holiday, or Yahoo is late).\n"
            f"Latest mood stays {mood.upper()} as of {latest_date:%a %d %b}.")


def download_failed_text(error: str, now: pd.Timestamp) -> str:
    today = now.tz_convert(TZ)
    return (f"Tether Regimes - STI - {today:%a %d %b %Y}\n\n"
            f"Couldn't download today's prices from Yahoo, so no mood update tonight.\n"
            f"({error[:200]})\nIt will try again at the next run.")


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(state: dict) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def log(message: str) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    stamp = pd.Timestamp.now(tz=TZ).strftime("%Y-%m-%d %H:%M:%S")
    with LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(f"{stamp}  {message}\n")
    print(message)
