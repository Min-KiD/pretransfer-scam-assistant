"""The app's runtime settings, read once from the environment or .env (core.llm.env_value; the environment wins).

Per call kind: the models tried in order (the fallback chain), seconds per attempt and retries after the first attempt.
Experiment scripts call core.llm directly and keep its defaults (600 s, 5 retries); only the app (core.session) uses
these.
"""
from __future__ import annotations

from .llm import env_value
from .scenarios import ROOT


def _number(name: str, default: float) -> float:
    v = env_value(name)
    return float(v) if v else default


CHAT_TIMEOUT = _number("CHAT_TIMEOUT", 20)  # one chat turn (core.chat.ask_next)
# A chat turn of a local: model (the LoRA on our GPU; D1 on an A5000: slowest turn 3.65 s in 100 sessions, E17 mean
# 1.9 s): a hung server costs the first turn this long before the next model of the chain. Its connect gives up after
# core.llm.LOCAL_CONNECT_TIMEOUT.
LOCAL_CHAT_TIMEOUT = _number("LOCAL_CHAT_TIMEOUT", 8)
READER_TIMEOUT = _number("READER_TIMEOUT", 30)  # one screenshot reading (core.reader)
WRITER_TIMEOUT = _number("WRITER_TIMEOUT", 20)  # table fill (dialog.dien_bang) and conclusion wording (viet_ket_luan)
APP_RETRIES = int(_number("APP_RETRIES", 1))  # every app call

LOCAL_SKIP_SECONDS = _number("LOCAL_SKIP_SECONDS", 60)  # after a local: model fails, the app skips local: models
# One JSON line per model call of the app (core.session; report: python -m app.usage_report): no text, no account.
USAGE_LOG = env_value("USAGE_LOG") or str(ROOT / "data/app/usage.jsonl")
# How the story table is filled at the end of a session (T1): per_message = one dien_bang call per user message, in
# parallel; whole = one call over the whole conversation (dialog.dien_bang_ca_cuoc).
TABLE_FILL = env_value("TABLE_FILL") or "per_message"
if TABLE_FILL not in ("per_message", "whole"):
    raise ValueError(f"TABLE_FILL={TABLE_FILL}: per_message or whole")
# Jev (core/jev.py): one score per saved report, for the staff queue only. JEV=on|off, default off; off without
# TYPESAFE_API_KEY. Seconds per attempt and retries of that call.
JEV = (env_value("JEV") or "off").strip().lower() == "on"
JEV_TIMEOUT = 5.0
JEV_RETRIES = 1
# New sessions one visitor (client IP; behind the proxy, the X-Forwarded-For it sets) may start per hour; 0 = no limit.
SESSIONS_PER_IP_HOUR = int(_number("SESSIONS_PER_IP_HOUR", 60))
# Light yellow (U2): what customers other than the one who reported see. nhac_nhe (default) = a neutral reminder and
# the chat open, never "đang bị báo cáo" nor the yellow band; khong = nothing (the label's own view).
LIGHT_YELLOW_OTHERS = (env_value("LIGHT_YELLOW_OTHERS") or "nhac_nhe").strip().lower()
if LIGHT_YELLOW_OTHERS not in ("nhac_nhe", "khong"):
    raise ValueError(f"LIGHT_YELLOW_OTHERS={LIGHT_YELLOW_OTHERS}: nhac_nhe or khong")


def _chain(name: str, single: str) -> list[str]:
    """A comma list (e.g. CHAT_MODELS=local:qwen3-4b-e13c,gemini-3.5-flash-lite,anthropic:claude-haiku-5-5), else
    the one model of the single-model setting, else the default."""
    v = env_value(name)
    if v:
        return [m.strip() for m in v.split(",") if m.strip()]
    return [env_value(single) or "gemini-3.5-flash-lite"]


WRITER_MODELS = _chain("WRITER_MODELS", "LLM_MODEL")
MODELS = {"chat": _chain("CHAT_MODELS", "CHAT_MODEL"), "reader": _chain("READER_MODELS", "READER_MODEL"),
          "dien_bang": WRITER_MODELS, "ket_luan": WRITER_MODELS}
TIMEOUT = {"chat": CHAT_TIMEOUT, "reader": READER_TIMEOUT, "dien_bang": WRITER_TIMEOUT, "ket_luan": WRITER_TIMEOUT}


def call_args(kind: str, model: str = "") -> dict:
    """The timeout and retries keyword arguments for one app call of this kind to this model."""
    local_chat = kind == "chat" and model.startswith("local:")
    return {"timeout": LOCAL_CHAT_TIMEOUT if local_chat else TIMEOUT[kind], "retries": APP_RETRIES}
