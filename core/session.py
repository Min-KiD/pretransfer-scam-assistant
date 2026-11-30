"""One conversation, as a JSON-serialisable state dict (stored per session_id by the API).

Flow (free asking, E2 and E13): the account lookup gives the code fields; on every turn the chat model (core.chat)
reads the conversation and either asks the next question (at most 3) or stops with a scenario guess. A screenshot is
read by core.reader; the chat model sees its messages and strings (E10 split). An account in the image one character
off the account being paid triggers one confirmation question, which does not count towards the 3.

The story table is filled once, when the session concludes, for the staff report: the model reads each user message
(dialog.dien_bang), then the screenshot's story fields are merged in. The scenario comes from the chat model; the
table only supplies the evidence, the distribution and the missing fields shown in the report.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

from . import chat, dialog, llm, reader
from .settings import call_args
from .infer import GENERIC_CHECKS, Conclusion, choose_field, conclude, evidence, posterior
from .lookup import ten_khop_tu_xung as name_match
from .scenarios import Scenario
from .schema import FIELDS, empty_table, set_value

MAX_QUESTIONS = chat.MAX_QUESTIONS
CONFIRM = "__xac_nhan__"
IMAGE_TAG = " [ảnh]"
READING_KEYS = ("messages", "accounts", "phones", "links", "amounts")  # what the chat model sees of a screenshot


def new_state(nhan_tai_khoan: str, loai_tai_khoan: str | None = None, ten_khop_tu_xung: str | None = None,
              so_tien: int | None = None) -> dict:
    t = set_value(empty_table(), "nhan_tai_khoan", nhan_tai_khoan, "tra_cuu", "nhãn tài khoản nhận")
    if loai_tai_khoan:
        t = set_value(t, "loai_tai_khoan", loai_tai_khoan, "tra_cuu", "loại tài khoản nhận")
    if ten_khop_tu_xung:
        t = set_value(t, "ten_khop_tu_xung", ten_khop_tu_xung, "tra_cuu", "so tên chủ tài khoản")
    return {"table": t, "asked": [], "guesses": [], "history": [], "done": False, "conclusion": None,
            "so_tien": so_tien, "pending": None, "confirm": None, "confirm_used": False, "calls": [],
            "co_anh": False, "reading": None, "image_fields": {}, "image_conflicts": [], "image_compared": False,
            "fill_log": [],  # per dien_bang call at the end: source, fields kept, fills dropped for a quote not in the message
            # name match is worked out by code once tu_xung is known; a caller that knows it passes it in
            "auto_ten_khop": ten_khop_tu_xung is None and loai_tai_khoan is not None}


def _log_call(state, kind, r):
    state["calls"].append({"kind": kind, "tokens_in": r.tokens_in, "tokens_out": r.tokens_out, "seconds": r.seconds,
                           "usd": r.usd})


def _account(state) -> str:
    t = state["table"]
    return chat.account_line(t["nhan_tai_khoan"], t["loai_tai_khoan"] or "khac", t["ten_khop_tu_xung"])


def _say(state, turn: dict) -> dict:
    state["history"].append({"role": "assistant", "text": turn["text"]})
    return {"role": "assistant", **turn}


def _next(state: dict, scen: dict[str, Scenario]) -> dict:
    """The confirmation question if one is due, else one chat turn: ask, or conclude."""
    if state["confirm"] and not state["confirm_used"]:
        state["confirm_used"], state["pending"] = True, CONFIRM
        return _say(state, {"kind": "xac_nhan", "text": state["confirm"]})
    asked = len(state["asked"])
    try:
        r = chat.ask_next(state["history"], scen, _account(state), asked, state["reading"], **call_args("chat"))
        _log_call(state, "chat", r)
        du_doan, q = r.parsed.du_doan, r.parsed.cau_hoi.strip()
    except llm.LLMError:  # no valid turn after the retries: stop without a guess, as sim/run.py does
        du_doan, q = chat.CHUA_DU, ""
    state["guesses"].append(du_doan)
    if q and asked < MAX_QUESTIONS:
        state["asked"].append(q)
        state["pending"] = None
        return _say(state, {"kind": "cau_hoi", "text": q, "du_doan": du_doan})
    return _conclude(state, scen, du_doan)


# ---------------------------------------------------------------- the end: table, conclusion
def apply_fills(state: dict, fills: list[dict], source: str) -> list[str]:
    changed = []
    for f in fills:
        state["table"] = set_value(state["table"], f["truong"], f["gia_tri"], source, f.get("trich", ""))
        changed.append(f["truong"])
    return changed


def _name_match(state):
    t = state["table"]
    if state["auto_ten_khop"] and t["tu_xung"] and t["ten_khop_tu_xung"] is None:
        m = name_match(t["loai_tai_khoan"], t["tu_xung"])
        if m:
            state["table"] = set_value(t, "ten_khop_tu_xung", m, "tra_cuu",
                                       f"tài khoản {t['loai_tai_khoan']}, người kia tự xưng {t['tu_xung']}")


def _merge_image(state):
    """The screenshot's story fields: lists join what the user said; a single value fills a gap, and if the user
    already said otherwise, mau_thuan_loi_ke_va_anh = co (a contradiction seen once stays)."""
    t = state["table"]
    conflicts, compared = list(state["image_conflicts"]), state["image_compared"]
    for n, v in state["image_fields"].items():
        if FIELDS[n].multi:
            t = set_value(t, n, sorted(set(t[n]) | set(v)) if t[n] else v, "anh", "đọc từ ảnh")
        elif t[n] is None:
            t = set_value(t, n, v, "anh", "đọc từ ảnh")
        else:
            compared = True
            if t[n] != v:
                conflicts.append(f"{n}: lời kể {t[n]}, ảnh {v}")
    state["table"] = t
    if conflicts or compared:
        state["table"] = set_value(t, "mau_thuan_loi_ke_va_anh", "co" if conflicts else "khong", "so_sanh_anh",
                                   "; ".join(conflicts) or "ảnh khớp lời kể và số tài khoản")


def fill_table(state: dict):
    """Fill the story table from every user message (in parallel, applied in order), then the screenshot."""
    msgs = [(i, m["text"].removesuffix(IMAGE_TAG)) for i, m in enumerate(state["history"]) if m["role"] == "user"]
    msgs = [(i, text) for i, text in msgs if text.strip()]
    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(lambda m: dialog.dien_bang(m[1], None, state["history"][:m[0]], **call_args("dien_bang")),
                              msgs))
    for (i, _), (fills, r, dropped) in zip(msgs, results):
        source = "tin_mo_dau" if i == 0 else "tra_loi"
        _log_call(state, "dien_bang", r)
        apply_fills(state, fills, source)
        state["fill_log"].append({"nguon": source, "dien": len(fills), "bo": dropped})
    _merge_image(state)
    _name_match(state)


def _conclude(state: dict, scen: dict[str, Scenario], du_doan: str) -> dict:
    fill_table(state)
    t = state["table"]
    base = conclude(t, scen)  # from the table: the distribution and the runner-up for the evidence
    if du_doan == chat.CHUA_DU:
        top, muc, signs, checks = base.top, chat.CHUA_DU, [], list(GENERIC_CHECKS)
        _, gains = choose_field(t, [], scen, posterior(t, scen))
        missing = sorted(gains, key=gains.get, reverse=True)[:3]
    else:
        s = scen[du_doan]
        top, muc = du_doan, "giong_chieu_lua" if s.nhom == "lua_dao" else "giong_binh_thuong"
        signs, checks, missing = list(s.dau_hieu), list(s.viec_can_kiem_tra), []
    second = next(k for k in base.phan_phoi if k != top)
    c = Conclusion(muc, top, base.phan_phoi.get(top, 0.0), base.phan_phoi, signs, checks,
                   evidence(t, top, second, scen), missing)
    r = dialog.viet_ket_luan(c, scen[top].ten, t, **call_args("ket_luan"))
    _log_call(state, "ket_luan", r)
    state["done"], state["pending"] = True, None
    state["conclusion"] = {**asdict(c), "ten": scen[top].ten, "nhom": scen[top].nhom, "loi": r.text}
    return _say(state, {"kind": "ket_luan", "text": r.text, "conclusion": state["conclusion"]})


# ---------------------------------------------------------------- turns
def add_image(state: dict, image: bytes) -> dict:
    """Read a chat screenshot: keep its messages and strings for the chat model and its story fields for the end.
    An account in the image one character off the account being paid goes to khong_chac (an E1 finding: that is
    usually a misread, not a contradiction) and triggers the one confirmation question."""
    fields, strings, unsure, results = reader.read_screenshot(image, **call_args("reader"))
    for r in results:
        _log_call(state, "doc_anh", r)
    out = (results[0].output or {}) if results else {}
    state["co_anh"] = True
    state["reading"] = {k: out.get(k, []) for k in READING_KEYS}
    for n, v in fields.items():
        old = state["image_fields"].get(n)
        state["image_fields"][n] = sorted(set(old) | set(v)) if FIELDS[n].multi and old else v
    t = state["table"]
    for k, vals in strings.items():
        t["chuoi_trich"][k] = sorted(set(t["chuoi_trich"][k]) | set(vals))
    t["khong_chac"] = sorted(set(t["khong_chac"]) | set(unsure))
    paying, accs = state.get("so_tk"), strings["account"]
    if paying and accs and paying not in accs:
        near = [a for a in accs if reader.one_char_off(a, paying)]
        if near:
            t["khong_chac"] = sorted(set(t["khong_chac"]) | {"chuoi:account"})
            if not state["confirm_used"]:
                state["confirm"] = (f"Số tài khoản trong ảnh mình đọc là {near[0]}, lệch một ký tự so với số bạn đang "
                                    f"nhập ({paying}). Bạn xem lại giúp số nào đúng nhé?")
        else:
            state["image_conflicts"].append(f"số tài khoản: đang chuyển {paying}, ảnh có {', '.join(accs)}")
    elif paying and paying in accs:
        state["image_compared"] = True
    return {"truong": sorted(fields), "chuoi": strings, "khong_chac": t["khong_chac"],
            "mau_thuan": list(state["image_conflicts"])}


def start(state: dict, scen: dict[str, Scenario], opening: str | None = None) -> dict:
    """With an opening message: it is not a question; the first chat turn follows. Without one: the fixed opening
    question, no model call; it is not in the history and does not count, so the user's reply is the opening message
    and the first chat prompt is the one the experiments sent."""
    t0 = time.perf_counter()
    if not (opening and opening.strip()):
        return {"role": "assistant", "kind": "mo_dau", "text": chat.OPENING_QUESTION, "seconds": 0.0}
    state["history"].append({"role": "user", "text": opening})
    turn = _next(state, scen)
    turn["seconds"] = round(time.perf_counter() - t0, 3)
    return turn


def answer(state: dict, scen: dict[str, Scenario], text: str, image: bytes | None = None) -> dict:
    """One user message (text and/or image), then ask or conclude. The answer to the confirmation question resolves
    the uncertain account and costs no question."""
    if state["done"]:
        raise ValueError("session already concluded")
    t0 = time.perf_counter()
    image_info = add_image(state, image) if image else None
    state["history"].append({"role": "user", "text": (text + IMAGE_TAG if image else text).strip()})
    if state["pending"] == CONFIRM:
        state["table"]["khong_chac"] = [k for k in state["table"]["khong_chac"] if k != "chuoi:account"]
        state["confirm"], state["pending"] = None, None
    turn = _next(state, scen)
    turn["seconds"] = round(time.perf_counter() - t0, 3)
    if image_info:
        turn["doc_anh"] = image_info
    return turn


def field_label(name: str) -> str:
    return FIELDS[name].label


__all__ = ["new_state", "start", "answer", "fill_table", "MAX_QUESTIONS"]
