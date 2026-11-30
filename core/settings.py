"""The app's runtime settings, read once from the environment or .env (core.llm.env_value; the environment wins).

Per call kind: seconds per attempt and retries after the first attempt. Experiment scripts call core.llm directly and
keep its defaults (600 s, 5 retries); only the app (core.session) uses these.
"""
from __future__ import annotations

from .llm import env_value


def _number(name: str, default: float) -> float:
    v = env_value(name)
    return float(v) if v else default


CHAT_TIMEOUT = _number("CHAT_TIMEOUT", 20)  # one chat turn (core.chat.ask_next)
READER_TIMEOUT = _number("READER_TIMEOUT", 30)  # one screenshot reading (core.reader)
WRITER_TIMEOUT = _number("WRITER_TIMEOUT", 20)  # table fill (dialog.dien_bang) and conclusion wording (viet_ket_luan)
APP_RETRIES = int(_number("APP_RETRIES", 1))  # every app call

TIMEOUT = {"chat": CHAT_TIMEOUT, "reader": READER_TIMEOUT, "dien_bang": WRITER_TIMEOUT, "ket_luan": WRITER_TIMEOUT}


def call_args(kind: str) -> dict:
    """The timeout and retries keyword arguments for one app call of this kind."""
    return {"timeout": TIMEOUT[kind], "retries": APP_RETRIES}
