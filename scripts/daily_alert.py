"""The evening job, run by Windows Task Scheduler after SGX closes.

Run from the project root:
  python scripts/daily_alert.py              # normal run (what the schedule does)
  python scripts/daily_alert.py --test       # send the latest summary now, marked [TEST]
  python scripts/daily_alert.py --dry-run    # print what would be sent, send nothing
  python scripts/daily_alert.py --no-download   # use the saved prices (for testing)
  python scripts/daily_alert.py --no-publish    # don't update the web page

After each new trading day it also rebuilds the web page and uploads it to
GitHub Pages; a publishing problem is logged but never stops the Telegram message.

Everything it does is written to logs/daily_alert.log.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tether import daily, live  # noqa: E402
from tether.data import download_prices, load_prices  # noqa: E402
from tether.features import build_features  # noqa: E402
from tether.notify import TelegramError, get_token, read_env, send_message  # noqa: E402
from tether.publish import SITE_DIR, PublishError, publish  # noqa: E402
from tether.site import build_site  # noqa: E402


def update_site(features, hist, day) -> None:
    """Rebuild and upload the web page. Problems are logged, never fatal."""
    try:
        build_site(features, hist, SITE_DIR)
        publish(SITE_DIR, f"Site for {day.date()}")
        daily.log("Web page updated.")
    except (PublishError, OSError, ValueError) as e:
        daily.log(f"Web page not updated: {e}")


def main() -> int:
    args = set(sys.argv[1:])
    test, dry = "--test" in args, "--dry-run" in args
    now = pd.Timestamp.now(tz=daily.TZ)
    state = daily.load_state()

    def send(text: str) -> bool:
        if dry:
            print("---- would send ----\n" + text + "\n--------------------")
            return True
        try:
            env = read_env()
            chat_id = env.get("TELEGRAM_CHAT_ID", "")
            if not chat_id:
                daily.log("No TELEGRAM_CHAT_ID in .env - run scripts/telegram_setup.py first.")
                return False
            send_message(get_token(env), chat_id, text)
            return True
        except TelegramError as e:
            daily.log(f"Sending failed: {e}")
            return False

    daily.log(f"Run started ({'test' if test else 'dry run' if dry else 'scheduled'}).")

    # 1. fresh prices
    if "--no-download" not in args:
        try:
            download_prices("^STI")
        except Exception as e:  # noqa: BLE001 - any download problem is reported, not hidden
            daily.log(f"Download failed: {e}")
            if state.get("last_notice") != str(now.date()) or test:
                if send(daily.download_failed_text(str(e), now)) and not (test or dry):
                    state["last_notice"] = str(now.date())
                    daily.save_state(state)
            return 1

    # 2. update the mood history (refits at month ends, labels new days)
    features = build_features(load_prices("^STI"))
    hist, notes = live.update(features, verbose=False)
    for n in notes:
        daily.log(n)

    # 3. decide and send
    report = live.current_regime(features, hist)
    decision = daily.decide(report.date, state, now)
    if test:
        decision = daily.Decision("summary", "test run")
    daily.log(f"Latest trading day {report.date.date()}: {report.mood}. "
              f"Decision: {decision.action} ({decision.reason}).")

    if decision.action == "summary":
        text = live.summary_text(report)
        if abs(report.daily_move) > daily.UNUSUAL_MOVE:
            text += (f"\n\nCheck: today's move of {np.expm1(report.daily_move):+.1%} is unusually "
                     "large - worth confirming the price is correct.")
        if test:
            text = "[TEST]\n" + text
        if send(text) and not (test or dry):
            state["last_reported"] = str(report.date.date())
            daily.save_state(state)
            daily.log("Summary sent.")
            if "--no-publish" not in args:
                update_site(features, hist, report.date)
    elif decision.action == "no_new_close":
        if send(daily.no_new_close_text(report.date, report.mood, now)) and not dry:
            state["last_notice"] = str(now.date())
            daily.save_state(state)
            daily.log("No-new-close notice sent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
