"""One-off: connect the Telegram bot.

Before running: put TELEGRAM_BOT_TOKEN in .env, open your bot in Telegram,
press Start and send it any message.

Run from the project root:  python scripts/telegram_setup.py
It finds your chat ID, saves it to .env and sends you a test message.
The token is never printed.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tether.notify import (ENV_FILE, TelegramError, find_private_chats, get_token,  # noqa: E402
                           read_env, send_message, set_env_value)


def main() -> int:
    if not ENV_FILE.exists():
        print(f"No .env file found at {ENV_FILE}. Create it with your bot token first.")
        return 1
    try:
        token = get_token(read_env())
        chats = find_private_chats(token)
    except TelegramError as e:
        print(f"Problem: {e}")
        return 1
    if not chats:
        print("The bot hasn't received any messages yet. Open your bot in Telegram, "
              "press Start, send it 'hi', then run this again.")
        return 1
    chat = chats[-1]
    if len(chats) > 1:
        print("Several people have messaged the bot; using the most recent: "
              f"{chat['name']} ({chat['id']}).")
    set_env_value("TELEGRAM_CHAT_ID", str(chat["id"]))
    try:
        send_message(token, str(chat["id"]),
                     "Tether Regimes is connected. You'll get the STI's mood here after "
                     "SGX closes on weekdays.")
    except TelegramError as e:
        print(f"Saved the chat ID, but the test message failed: {e}")
        return 1
    print(f"Connected to {chat['name'] or 'your chat'} (chat ID {chat['id']}), saved to .env. "
          "A test message was sent - check Telegram.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
