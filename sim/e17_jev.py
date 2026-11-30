"""E17 part 3: Jev (TypeSafe System One) as a second opinion at the conclusion, offline on the E17 part 2 sessions.

One Jev call per (case, arm), a Choice over the 25 scenario ids (each option is "ten - mo_ta"):
  q_known, q_unknown, f_unknown   Jev reads the whole conversation of that arm's session
                                  (experiments/E17/<arm>/sessions.jsonl) and the account line as that arm's assistant
                                  saw it ("chưa rõ có khớp" in the unknown arms, the case's value in q_known).
  opening                         Jev alone: the opening message and the account line with "chưa rõ có khớp", no
                                  question asked (the answer to "why not Jev only").
The catalogue goes to Jev once, as the Choice's criteria; E16 also put it in the state, which doubled the input
tokens for the same text. No new chat session is run. Jev over its REST API (key TYPESAFE_API_KEY in the environment
or .env), model pinned; price 0.042 USD per million input tokens, output free. Order: the seeded round-robin of
part 2 (seed 20261130).

    python -m sim.e17_jev --arms q_unknown --limit 20   # pilot
    python -m sim.e17_jev [--arms q_known,q_unknown,f_unknown,opening] [--cap-usd 0.5] [--workers 8]
Rows: experiments/E17/jev/rows.jsonl (resumable, key = case x arm; an errored row is redone on the next run).
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from core import llm
from core.scenarios import ROOT, load
from sim.e5 import load_cases, stratified
from sim.run import account_line, history_text

E17 = ROOT / "experiments/E17"
OUT = E17 / "jev"
CASES = ROOT / "sim/cases_v2"
SESSION_ARMS = ("q_known", "q_unknown", "f_unknown")
ARMS = SESSION_ARMS + ("opening",)
UNKNOWN = {"q_unknown", "f_unknown", "opening"}
ORDER_SEED = 20261130
JEV_MODEL = "jev-1.14.0"  # pinned, as in E16
JEV_URL = "https://api.typesafe.ai/v1/systemone"
JEV_USD_PER_TOKEN = 0.042 / 1e6

CHAT_INSTRUCTIONS = ("Người dùng sắp chuyển tiền và đã trò chuyện với trợ lý (`cuoc_tro_chuyen`; \"Bạn\" là người "
                     "dùng, \"Trợ lý\" là trợ lý), kèm kết quả tra cứu tài khoản nhận (`tra_cuu_tai_khoan`). Câu "
                     "chuyện này giống tình huống nào nhất trong danh mục?")
OPENING_INSTRUCTIONS = ("Người dùng sắp chuyển tiền và kể lại vì sao (`tin_nhan_mo_dau`), kèm kết quả tra cứu tài "
                        "khoản nhận (`tra_cuu_tai_khoan`). Câu chuyện này giống tình huống nào nhất trong danh mục?")


def seen_line(case, arm) -> str:
    """The account line as the arm's assistant saw it (sim.run.run_tu_do with name_match)."""
    if arm in UNKNOWN:
        case = {**case, "tai_khoan": {**case["tai_khoan"], "ten_khop_tu_xung": None}}
    return account_line(case)


def jev_state(case, arm, session) -> dict:
    if arm == "opening":
        return {"tin_nhan_mo_dau": case["tin_mo_dau"], "tra_cuu_tai_khoan": seen_line(case, arm)}
    return {"cuoc_tro_chuyen": history_text(session["history"]), "tra_cuu_tai_khoan": seen_line(case, arm)}


def jev_questions(arm, scen) -> dict:
    return {"kich_ban": {"type": "choice",
                         "instructions": OPENING_INSTRUCTIONS if arm == "opening" else CHAT_INSTRUCTIONS,
                         "criteria": {s.id: f"{s.ten} - {s.mo_ta}" for s in scen.values()}}}


def jev_call(state: dict, questions: dict, key: str, retries: int = 5) -> dict:
    last = ""
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        try:
            r = httpx.post(JEV_URL, headers={"Authorization": f"Bearer {key}"}, timeout=60,
                           json={"model": JEV_MODEL, "state": state, "questions": questions})
        except httpx.HTTPError as e:
            last = f"{type(e).__name__}: {e}"
        else:
            if r.status_code == 200:
                return {**r.json(), "seconds": round(time.perf_counter() - t0, 3), "retries": attempt}
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code < 500 and r.status_code != 429:
                raise llm.LLMError(last)
            wait = float(r.headers.get("retry-after") or 0)
            if wait:
                time.sleep(wait)
                continue
        time.sleep(min(30, 2 ** attempt) + random.random())
    raise llm.LLMError(last)


def run_one(case, arm, session, scen, key) -> dict:
    state = jev_state(case, arm, session)
    out = jev_call(state, jev_questions(arm, scen), key)
    a = out["answers"]["kich_ban"]
    probs = a["probabilities"]
    tokens = out["usage"]["input_tokens"]
    row = {"pred": a["choice"], "p_top": probs[a["choice"]], "confidence": a.get("confidence"), "probs": probs,
           "p_scam": sum(p for sid, p in probs.items() if scen[sid].nhom == "lua_dao"), "model": out["model"],
           "tokens_in": tokens, "seconds": out["seconds"], "retries": out["retries"],
           "usd": tokens * JEV_USD_PER_TOKEN, "state": state}
    if session is not None:
        row["chat_pred"] = session["preds"][-1]
    return row


def load_rows(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")] if path.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cap-usd", type=float, default=0.5, help="Jev spend of E17 part 3, recorded rows included")
    ap.add_argument("--limit", type=int, default=0, help="first N cases of the seeded order (pilot)")
    ap.add_argument("--out", default=str(OUT.relative_to(ROOT)), help="rows.jsonl goes here")
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    assert set(arms) <= set(ARMS), arms
    scen, issues = load()
    assert not issues, issues
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rows.jsonl"
    rows = load_rows(path)
    key = llm.env_value("TYPESAFE_API_KEY")
    assert key, "TYPESAFE_API_KEY missing"
    sessions = {arm: {r["case"]: r for r in load_rows(E17 / arm / "sessions.jsonl") if "preds" in r}
                for arm in SESSION_ARMS if arm in arms}
    cases = [c for c, _ in stratified([(c, None) for c in load_cases(CASES)], ORDER_SEED)]
    if a.limit:
        cases = cases[:a.limit]
    done = {(r["case"], r["arm"]) for r in rows if "pred" in r}
    jobs = [(c, arm) for c in cases for arm in arms if (c["id"], arm) not in done]
    spent = sum(r.get("usd", 0) for r in rows)
    lock, stop = threading.Lock(), threading.Event()
    print(f"{len(jobs)} jobs, {spent:.4f} USD recorded, cap {a.cap_usd}", flush=True)

    def one(c, arm):
        nonlocal spent
        if stop.is_set():
            return
        try:
            r = run_one(c, arm, sessions[arm][c["id"]] if arm in SESSION_ARMS else None, scen, key)
        except (llm.LLMError, KeyError) as e:
            r = {"error": f"{type(e).__name__}: {e}", "usd": 0}
        row = {"case": c["id"], "arm": arm, "kich_ban": c["kich_ban"], "nhom": c["nhom"], **r}
        with lock:
            spent += row["usd"]
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if spent > a.cap_usd * 0.95:
                stop.set()

    with ThreadPoolExecutor(a.workers) as ex:
        for i, fut in enumerate(as_completed([ex.submit(one, c, arm) for c, arm in jobs]), 1):
            fut.result()
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}, {spent:.4f} USD", flush=True)
    rows = list({(r["case"], r["arm"]): r for r in load_rows(path)}.values())  # a redone errored row wins
    errs = sum("error" in r for r in rows)
    print(f"{'STOPPED at the cost cap; ' if stop.is_set() else ''}{len(rows)} rows, {errs} errors, "
          f"{spent:.4f} USD", flush=True)


if __name__ == "__main__":
    main()
