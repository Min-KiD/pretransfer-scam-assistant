"""E16: Jev (TypeSafe's System One model) as the reason step, from the opening message only.

One decision per case on test set v2 (sim/cases_v2, 475 cases), no simulated user, no questions:
  jev         Jev gets the opening message, the account lookup line and the catalogue as `state`, and two questions in
              one request: a Choice over the 25 scenario ids (each option is "ten - mo_ta") and a companion Noul
              "does one scenario clearly fit?". jev_gated: the Choice, or chua_du_can_cu when the Noul is below 0.5.
  flash_lite  the chat prompt of every chat experiment (core.chat.FREE_PROMPT) at turn 0 (no question asked yet), the
              same call T6 made first: its du_doan is the guess before any question. Rerun the same day for a paired
              comparison (the T6 rows are on the GPU server).
Jev is called over its REST API (POST https://api.typesafe.ai/v1/systemone, key TYPESAFE_API_KEY in the environment
or .env); prices: Jev 0.042 USD per million input tokens, output free.

    python -m sim.e16_jev --limit 10        # smoke test
    python -m sim.e16_jev [--arms jev,flash_lite] [--cap-usd 0.5] [--workers 8]
    python -m sim.e16_jev --report-only
Rows: experiments/E16/rows.jsonl (resumable, key = case x arm); report: experiments/E16/report.md.
"""
from __future__ import annotations

import argparse
import json
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from core import llm
from core.chat import CHUA_DU, FREE_PROMPT, INSTRUCTION_ASK, catalog_text, history_text
from core.scenarios import ROOT, load
from sim.e5 import load_cases
from sim.run import account_line, bootstrap, free_schema

OUT = ROOT / "experiments/E16"
CASES = ROOT / "sim/cases_v2"
ARMS = ("jev", "flash_lite")
FLASH = "gemini-3.5-flash-lite"
JEV_MODEL = "jev-1.14.0"  # pinned, not jev-latest: an alias can move between runs
JEV_URL = "https://api.typesafe.ai/v1/systemone"
# Jev's list price, input tokens only (output free), typed from the TypeSafe API pricing on 2026-11-30, the run day.
JEV_USD_PER_TOKEN = 0.042 / 1e6
# Fixed before the run, not tuned: the gate the docstring declares; the report scores this one value only.
NOUL_GATE = 0.5

CHOICE_INSTRUCTIONS = ("Người dùng sắp chuyển tiền và kể lại vì sao (`tin_nhan_mo_dau`), kèm kết quả tra cứu tài khoản "
                       "nhận (`tra_cuu_tai_khoan`). Câu chuyện này giống tình huống nào nhất trong danh mục?")
NOUL_INSTRUCTIONS = ("Người dùng sắp chuyển tiền và kể lại vì sao (`tin_nhan_mo_dau`), kèm kết quả tra cứu tài khoản "
                     "nhận (`tra_cuu_tai_khoan`). Lời kể có đủ chi tiết để khớp rõ với đúng một tình huống trong "
                     "`danh_muc_tinh_huong` không?")


def jev_state(case, scen) -> dict:
    return {"tin_nhan_mo_dau": case["tin_mo_dau"], "tra_cuu_tai_khoan": account_line(case),
            "danh_muc_tinh_huong": catalog_text(scen)}


def jev_questions(scen) -> dict:
    return {"kich_ban": {"type": "choice", "instructions": CHOICE_INSTRUCTIONS,
                         "criteria": {s.id: f"{s.ten} - {s.mo_ta}" for s in scen.values()}},
            "khop_ro": {"type": "noul", "instructions": NOUL_INSTRUCTIONS}}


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
                return {**r.json(), "seconds": round(time.perf_counter() - t0, 3)}
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code < 500 and r.status_code != 429:
                raise llm.LLMError(last)
            wait = float(r.headers.get("retry-after") or 0)
            if wait:
                time.sleep(wait)
                continue
        time.sleep(min(30, 2 ** attempt) + random.random())
    raise llm.LLMError(last)


def run_jev(case, scen, key) -> dict:
    out = jev_call(jev_state(case, scen), jev_questions(scen), key)
    a, n = out["answers"]["kich_ban"], out["answers"]["khop_ro"]["noul"]
    probs = a["probabilities"]
    tokens = out["usage"]["input_tokens"]
    return {"pred": a["choice"], "pred_gated": a["choice"] if n >= NOUL_GATE else CHUA_DU, "p_top": probs[a["choice"]],
            "confidence": a.get("confidence"), "noul": n,
            "top3": sorted(probs, key=probs.get, reverse=True)[:3], "model": out["model"], "tokens_in": tokens,
            "seconds": out["seconds"], "usd": tokens * JEV_USD_PER_TOKEN}


def run_flash(case, scen) -> dict:
    prompt = FREE_PROMPT.format(catalog=catalog_text(scen), chua_du=CHUA_DU, account=account_line(case), asked=0,
                                instruction=INSTRUCTION_ASK,
                                history=history_text([{"role": "user", "text": case["tin_mo_dau"]}]), image_block="")
    r = llm.generate(prompt, schema=free_schema(list(scen)), model=FLASH)
    o = r.output or {}
    pred = o.get("du_doan") if o.get("du_doan") in scen or o.get("du_doan") == CHUA_DU else CHUA_DU
    return {"pred": pred, "asks": bool((o.get("cau_hoi") or "").strip()), "model": FLASH, "tokens_in": r.tokens_in,
            "seconds": r.seconds, "usd": r.usd}


# ---------------------------------------------------------------- scoring
def group(pred, scen):
    return "chua_du" if pred == CHUA_DU else scen[pred].nhom


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p. A copy of sim.e10_d.mcnemar_p (same formula, same values), kept here so this
    script does not import the E10 part D module."""
    import math
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def summary(rows, scen, key="pred") -> dict:
    n = len(rows)
    scam = [r for r in rows if r["nhom"] == "lua_dao"]
    ordi = [r for r in rows if r["nhom"] == "binh_thuong"]
    ok = [float(r[key] == r["kich_ban"]) for r in rows]
    lo, hi = bootstrap(ok)
    return {"n": n, "correct": sum(ok), "acc": sum(ok) / n, "lo": lo, "hi": hi,
            "scam_ordinary": sum(group(r[key], scen) == "binh_thuong" for r in scam), "n_scam": len(scam),
            "ordinary_flagged": sum(group(r[key], scen) == "lua_dao" for r in ordi), "n_ord": len(ordi),
            "chua_du": sum(r[key] == CHUA_DU for r in rows)}


def paired(a_rows, b_rows, ka="pred", kb="pred") -> dict:
    a = {r["case"]: r[ka] == r["kich_ban"] for r in a_rows}
    b = {r["case"]: r[kb] == r["kich_ban"] for r in b_rows}
    common = sorted(set(a) & set(b))
    d = [float(a[c]) - float(b[c]) for c in common]
    lo, hi = bootstrap(d)
    ao, bo = sum(a[c] and not b[c] for c in common), sum(b[c] and not a[c] for c in common)
    return {"n": len(common), "diff": sum(d) / len(d), "lo": lo, "hi": hi, "a_only": ao, "b_only": bo,
            "p": mcnemar_p(ao, bo)}


def pct(x):
    return f"{100 * x:.1f}%"


def report(rows, scen) -> str:
    by = {arm: [r for r in rows if r["arm"] == arm and "pred" in r] for arm in ARMS}
    lines = ["# E16: Jev as the reason step, opening message only", "",
             f"Test set v2 ({len({r['case'] for r in rows})} cases), one decision per case, no question asked. "
             f"Jev model {', '.join(sorted({r['model'] for r in by['jev']})) or '-'}; flash-lite = the chat prompt at "
             "turn 0. Brackets: bootstrap 95%.", "",
             "| Arm | Correct scenario | Scam called ordinary | Ordinary flagged | Not enough evidence | USD total | USD/case | "
             "s/case mean / median / p90 |",
             "|---|---|---|---|---|---|---|---|"]
    arms = [("jev", "pred", "Jev, Choice only"), ("jev", "pred_gated", f"Jev, Choice + Noul gate {NOUL_GATE}"),
            ("flash_lite", "pred", "flash-lite, turn 0")]
    for arm, key, name in arms:
        rs = by[arm]
        if not rs:
            continue
        s = summary(rs, scen, key)
        usd = sum(r["usd"] for r in rs)
        secs = sorted(r["seconds"] for r in rs)
        sec = f"{mean(secs):.2f} / {secs[len(secs) // 2]:.2f} / {secs[int(len(secs) * 0.9)]:.2f}"
        lines.append(f"| {name} | {pct(s['acc'])} ({s['correct']:.0f}/{s['n']}) [{pct(s['lo'])}-{pct(s['hi'])}] | "
                     f"{s['scam_ordinary']}/{s['n_scam']} | {s['ordinary_flagged']}/{s['n_ord']} | {s['chua_du']} | "
                     f"{usd:.4f} | {usd / len(rs):.5f} | {sec} |")
    if by["jev"] and by["flash_lite"]:
        lines += ["", "Paired on the same cases (Jev minus flash-lite, correct scenario; exact McNemar p):", ""]
        for key, name in (("pred", "Choice only"), ("pred_gated", "Choice + Noul gate")):
            p = paired(by["jev"], by["flash_lite"], key)
            lines.append(f"- {name}: {100 * p['diff']:+.1f} points [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}], "
                         f"Jev only right {p['a_only']}, flash-lite only right {p['b_only']}, p {p['p']:.2g} (n {p['n']})")
    if by["jev"]:
        lines += ["", "Calibration of Jev's Choice (probability of its pick vs how often the pick is right):", "",
                  "| Jev probability | Cases | Right |", "|---|---|---|"]
        for lo_, hi_ in ((0, .5), (.5, .7), (.7, .9), (.9, 1.01)):
            b = [r for r in by["jev"] if lo_ <= r["p_top"] < hi_]
            if b:
                right = sum(r["pred"] == r["kich_ban"] for r in b)
                lines.append(f"| {lo_:.1f}-{min(hi_, 1):.1f} | {len(b)} | {pct(right / len(b))} |")
        top3 = sum(r["kich_ban"] in r["top3"] for r in by["jev"]) / len(by["jev"])
        lines += ["", f"Right scenario in Jev's top 3: {pct(top3)}.",
                  f"Noul by truth: scam mean {mean([r['noul'] for r in by['jev'] if r['nhom'] == 'lua_dao']):.2f}, "
                  f"ordinary mean {mean([r['noul'] for r in by['jev'] if r['nhom'] == 'binh_thuong']):.2f}; "
                  f"Noul when the Choice is right {mean([r['noul'] for r in by['jev'] if r['pred'] == r['kich_ban']]):.2f}, "
                  f"wrong {mean([r['noul'] for r in by['jev'] if r['pred'] != r['kich_ban']]):.2f}."]
        lines += ["", "Per scenario (correct, Choice only / flash-lite):", "", "| Scenario | Group | Jev | flash-lite |",
                  "|---|---|---|---|"]
        fl = {r["case"]: r for r in by["flash_lite"]}
        for sid, s in scen.items():
            j = [r for r in by["jev"] if r["kich_ban"] == sid]
            f = [fl[r["case"]] for r in j if r["case"] in fl]
            lines.append(f"| {sid} | {s.nhom} | {sum(r['pred'] == sid for r in j)}/{len(j)} | "
                         f"{sum(r['pred'] == sid for r in f)}/{len(f) if f else '-'} |")
        conf = Counter((r["kich_ban"], r["pred"]) for r in by["jev"] if r["pred"] != r["kich_ban"])
        lines += ["", "Jev's most common mistakes (truth -> pick):", ""]
        lines += [f"- {t} -> {p}: {k}" for (t, p), k in conf.most_common(10)]
    if by["jev"] and by["flash_lite"]:
        lines += ["", "As a stop rule (decide now vs ask a question): Jev stops when its pick's probability reaches the "
                  "threshold; flash-lite stops when it leaves `cau_hoi` empty. Accuracy and misses on the cases it stops on:",
                  "", "| Rule | Stops on | Right when it stops | Scams called ordinary when it stops |", "|---|---|---|---|"]
        for t in (0.7, 0.8, 0.9, 0.95):
            st = [r for r in by["jev"] if r["p_top"] >= t]
            lines.append(f"| Jev p >= {t} | {len(st)} ({pct(len(st) / len(by['jev']))}) | "
                         f"{pct(mean([float(r['pred'] == r['kich_ban']) for r in st]))} | "
                         f"{sum(r['nhom'] == 'lua_dao' and group(r['pred'], scen) == 'binh_thuong' for r in st)} |")
        st = [r for r in by["flash_lite"] if not r["asks"]]
        lines.append(f"| flash-lite, no question | {len(st)} ({pct(len(st) / len(by['flash_lite']))}) | "
                     f"{pct(mean([float(r['pred'] == r['kich_ban']) for r in st]))} | "
                     f"{sum(r['nhom'] == 'lua_dao' and group(r['pred'], scen) == 'binh_thuong' for r in st)} |")
    errs = [r for r in rows if "error" in r]
    if errs:
        lines += ["", f"Errors: {len(errs)} (first: {errs[0]['error'][:200]})"]
    return "\n".join(lines) + "\n"


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def load_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cap-usd", type=float, default=0.5, help="Jev + Gemini spend of E16, recorded rows included")
    ap.add_argument("--limit", type=int, default=0, help="first N cases (seeded order), rows still kept")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    scen, issues = load()
    assert not issues, issues
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "rows.jsonl"
    rows = load_rows(path)
    if not a.report_only:
        key = llm.env_value("TYPESAFE_API_KEY")
        cases = load_cases(CASES)
        random.Random(20261130).shuffle(cases)
        if a.limit:
            cases = cases[:a.limit]
        done = {(r["case"], r["arm"]) for r in rows if "pred" in r}
        jobs = [(c, arm) for c in cases for arm in a.arms.split(",") if (c["id"], arm) not in done]
        spent = sum(r.get("usd", 0) for r in rows)
        lock, stop = threading.Lock(), threading.Event()
        print(f"{len(jobs)} jobs, {spent:.4f} USD recorded, cap {a.cap_usd}")

        def one(c, arm):
            nonlocal spent
            if stop.is_set():
                return
            try:
                r = run_jev(c, scen, key) if arm == "jev" else run_flash(c, scen)
            except llm.LLMError as e:
                r = {"error": str(e), "usd": 0}
            row = {"case": c["id"], "arm": arm, "kich_ban": c["kich_ban"], "nhom": c["nhom"], **r}
            with lock:
                spent += row["usd"]
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if spent > a.cap_usd * 0.95:
                    stop.set()

        with ThreadPoolExecutor(a.workers) as ex:
            for fut in as_completed([ex.submit(one, c, arm) for c, arm in jobs]):
                fut.result()
        if stop.is_set():
            print(f"stopped by the cost cap: {spent:.4f} USD")
        rows = load_rows(path)
        rows = list({(r["case"], r["arm"]): r for r in rows}.values())  # an errored row redone later wins
    (OUT / "report.md").write_text(report(rows, scen), encoding="utf-8")
    print((OUT / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
