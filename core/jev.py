"""Jev (TypeSafe System One, pinned jev-1.14.0): a score per finished session that orders the staff queue (R1 Part C;
the rule pre-registered and passed in E17 Part 4). It never touches the customer's verdict, the account label or
anything the customer sees.

    submit(state, scen, store)   after the report is saved: one call in the background; store(fields) gets
                                 {jev_diem, jev_chon, jev_p, jev_model} when Jev answered, nothing otherwise
On: settings.JEV (JEV=on) and TYPESAFE_API_KEY set; otherwise no request. The request is the one of sim/e17_jev.py
(origin/e17-app-conditions 242803b): state = the conversation the chat model read last (the conclusion message is not
sent) and the account line it saw; one Choice over the 25 scenario ids, each option "ten - mo_ta", the catalogue sent
once as the criteria. Score (jev_diem) = the probability mass on the scam scenarios; jev_chon the pick, jev_p its
probability. settings.JEV_TIMEOUT (5 s) per attempt, settings.JEV_RETRIES (1); any failure: no score. Every call is
one usage-log line, kind jev (core.session.record).
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from . import chat, llm, session, settings
from .prices import PRICES

MODEL = "jev-1.14.0"
URL = "https://api.typesafe.ai/v1/systemone"
INSTRUCTIONS = ("Người dùng sắp chuyển tiền và đã trò chuyện với trợ lý (`cuoc_tro_chuyen`; \"Bạn\" là người dùng, "
                "\"Trợ lý\" là trợ lý), kèm kết quả tra cứu tài khoản nhận (`tra_cuu_tai_khoan`). Câu chuyện này "
                "giống tình huống nào nhất trong danh mục?")
log = logging.getLogger(__name__)
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="jev")


def _key() -> str | None:
    return llm.env_value("TYPESAFE_API_KEY")


def enabled() -> bool:
    return settings.JEV and bool(_key())


def request(state: dict, scen: dict) -> dict:
    saw = state["chat_saw"]
    return {"model": MODEL,
            "state": {"cuoc_tro_chuyen": chat.history_text(state["history"][:saw["turns"]]),
                      "tra_cuu_tai_khoan": saw["account"]},
            "questions": {"kich_ban": {"type": "choice", "instructions": INSTRUCTIONS,
                                       "criteria": {s.id: f"{s.ten} - {s.mo_ta}" for s in scen.values()}}}}


def _post(body: dict, key: str) -> dict:
    r = httpx.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=settings.JEV_TIMEOUT)
    if r.status_code != 200:
        raise llm.LLMError(f"HTTP {r.status_code}: {r.text[:200]}", f"http {r.status_code}")
    return r.json()


def _fields(out: dict, scen: dict) -> dict:
    """What is stored with the report. Raises KeyError/TypeError on a reply without a known pick."""
    a = out["answers"]["kich_ban"]
    probs, pick = a["probabilities"], a["choice"]
    if pick not in scen:
        raise KeyError(pick)
    return {"jev_diem": sum(p for sid, p in probs.items() if sid in scen and scen[sid].nhom == "lua_dao"),
            "jev_chon": pick, "jev_p": probs[pick], "jev_model": out.get("model") or MODEL}


def score(state: dict, scen: dict) -> dict | None:
    """One Jev call for a finished session (with the retry): the fields to store, or None. Logged as kind jev."""
    body, failed, t0 = request(state, scen), [], time.perf_counter()
    for _ in range(settings.JEV_RETRIES + 1):
        try:
            out = _post(body, _key())
            fields = _fields(out, scen)
            tokens = int(out["usage"]["input_tokens"])
        except (httpx.HTTPError, llm.LLMError) as e:
            reason = getattr(e, "reason", None) or llm.reason_of(e)
        except (KeyError, TypeError, ValueError):  # not the reply shape asked for (ValueError: not JSON)
            reason = "invalid"
        else:
            seconds = time.perf_counter() - t0
            r = llm.Result(None, "", tokens, 0, round(seconds, 3), tokens * PRICES[MODEL][0] / 1e6, MODEL)
            session.record(state, "jev", MODEL, r, failed, seconds)
            return fields
        failed.append({"model": MODEL, "reason": reason})
        if reason.startswith("http 4") and reason != "http 429":  # the request itself is wrong: a retry gets the same
            break
    session.record(state, "jev", None, None, failed, time.perf_counter() - t0)
    return None


def _run(state: dict, scen: dict, store):
    try:
        fields = score(state, scen)
        if fields:
            store(fields)
    except Exception:  # a background thread: nothing above it would see the error
        log.exception("jev score failed")


def submit(state: dict, scen: dict, store):
    """Score a finished session in the background (the caller has already answered the customer)."""
    return _pool.submit(_run, state, scen, store)
