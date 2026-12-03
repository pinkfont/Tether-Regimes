"""The evening job's rules and the .env handling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tether import notify  # noqa: E402
from tether.daily import decide  # noqa: E402

SGT = "Asia/Singapore"
TUE = pd.Timestamp("2026-12-01")


def at(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=SGT)


def test_new_day_is_sent_once():
    assert decide(TUE, {}, at("2026-12-01 18:30")).action == "summary"
    sent = {"last_reported": "2026-12-01"}
    assert decide(TUE, sent, at("2026-12-01 18:45")).action == "nothing"


def test_missed_evening_is_caught_up_next_morning():
    # laptop was off on Tue evening; on Wed morning Tue's close is still unreported
    state = {"last_reported": "2026-11-30"}
    assert decide(TUE, state, at("2026-12-02 08:00")).action == "summary"


def test_weekday_without_new_close_sends_one_notice():
    state = {"last_reported": "2026-12-01"}
    wed_evening = at("2026-12-02 18:30")
    assert decide(TUE, state, wed_evening).action == "no_new_close"
    state["last_notice"] = "2026-12-02"
    assert decide(TUE, state, wed_evening).action == "nothing"


def test_quiet_before_close_and_at_weekends():
    state = {"last_reported": "2026-12-04"}            # Friday reported
    fri = pd.Timestamp("2026-12-04")
    assert decide(fri, state, at("2026-12-05 18:30")).action == "nothing"   # Saturday
    assert decide(fri, state, at("2026-12-07 10:00")).action == "nothing"   # Monday morning


def test_env_file_with_notepad_bom_quotes_and_spaces(tmp_path):
    env = tmp_path / ".env"
    env.write_bytes("﻿TELEGRAM_BOT_TOKEN = \"123:abc\"\n# comment\n".encode("utf-8"))
    assert notify.read_env(env) == {"TELEGRAM_BOT_TOKEN": "123:abc"}
    notify.set_env_value("TELEGRAM_CHAT_ID", "42", env)
    notify.set_env_value("TELEGRAM_CHAT_ID", "43", env)    # replaced, not duplicated
    assert notify.read_env(env) == {"TELEGRAM_BOT_TOKEN": "123:abc", "TELEGRAM_CHAT_ID": "43"}
    assert "# comment" in env.read_text(encoding="utf-8")


def test_find_private_chats_reads_updates(monkeypatch):
    updates = [{"message": {"chat": {"id": 7, "type": "private", "first_name": "Isaac"}}},
               {"message": {"chat": {"id": -5, "type": "group", "title": "x"}}}]
    monkeypatch.setattr(notify, "_call", lambda token, method, params=None: updates)
    assert notify.find_private_chats("1:a") == [{"id": 7, "name": "Isaac"}]


def test_send_message_builds_the_right_request(monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"ok": True, "result": {}}).encode()

    def fake_urlopen(url, data=None, timeout=None):
        seen["url"], seen["data"] = url, data.decode()
        return Resp()

    monkeypatch.setattr(notify.urllib.request, "urlopen", fake_urlopen)
    notify.send_message("123:abc", "42", "hello")
    assert seen["url"].endswith("/bot123:abc/sendMessage")
    assert "chat_id=42" in seen["data"] and "text=hello" in seen["data"]
