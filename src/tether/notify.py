"""Telegram messaging and the .env settings file.

Settings live in a `.env` file in the project folder (never uploaded - see
.gitignore):
    TELEGRAM_BOT_TOKEN=123456:ABC...   (from @BotFather)
    TELEGRAM_CHAT_ID=987654321         (found by scripts/telegram_setup.py)

Only the Python standard library is used, so there is nothing extra to install.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"
API = "https://api.telegram.org/bot{token}/{method}"


class TelegramError(RuntimeError):
    pass


# ------------------------------------------------------------------ settings
def read_env(path: Path | None = None) -> dict[str, str]:
    """Read KEY=VALUE lines. Copes with Notepad's invisible BOM, quotes,
    spaces and comment lines."""
    path = path or ENV_FILE
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def set_env_value(key: str, value: str, path: Path | None = None) -> None:
    """Add or replace one KEY=VALUE line, keeping every other line as it is."""
    path = path or ENV_FILE
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.exists() else []
    replaced = False
    for i, line in enumerate(lines):
        if line.strip().split("=", 1)[0].strip() == key:
            lines[i] = f"{key}={value}"
            replaced = True
    if not replaced:
        lines.append(f"{key}={value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def get_token(env: dict[str, str]) -> str:
    token = env.get("TELEGRAM_BOT_TOKEN", "")
    if ":" not in token:
        raise TelegramError("No valid TELEGRAM_BOT_TOKEN in .env (it should look like "
                            "123456789:ABC...). See README > Telegram bot.")
    return token


# ------------------------------------------------------------------ Telegram API
def _call(token: str, method: str, params: dict | None = None, timeout: int = 20) -> dict:
    url = API.format(token=token, method=method)
    data = urllib.parse.urlencode(params).encode() if params else None
    try:
        with urllib.request.urlopen(url, data=data, timeout=timeout) as resp:
            body = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            desc = json.loads(e.read().decode()).get("description", "")
        except Exception:  # noqa: BLE001
            desc = ""
        hint = " - check the token in .env" if e.code in (401, 404) else ""
        raise TelegramError(f"Telegram said {e.code} {desc}{hint}") from None
    except urllib.error.URLError as e:
        raise TelegramError(f"Could not reach Telegram ({e.reason}). "
                            "Is the internet connected?") from None
    if not body.get("ok"):
        raise TelegramError(f"Telegram error: {body.get('description', body)}")
    return body["result"]


def find_private_chats(token: str) -> list[dict]:
    """People who have recently messaged the bot: [{'id':..., 'name':...}], newest last."""
    chats = {}
    for upd in _call(token, "getUpdates"):
        msg = upd.get("message") or upd.get("edited_message") or {}
        chat = msg.get("chat", {})
        if chat.get("type") == "private":
            name = " ".join(filter(None, [chat.get("first_name"), chat.get("last_name")]))
            chats[chat["id"]] = {"id": chat["id"], "name": name or chat.get("username", "")}
    return list(chats.values())


def send_message(token: str, chat_id: str, text: str) -> None:
    """Send plain text (Telegram's limit is 4096 characters)."""
    _call(token, "sendMessage", {"chat_id": chat_id, "text": text[:4096],
                                 "disable_web_page_preview": "true"})
