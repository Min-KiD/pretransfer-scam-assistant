"""One conversation, as a JSON-serialisable state dict (stored per session_id by the API).

Flow (free asking, E2 and E13): the account lookup gives the code fields; on every turn the chat model (core.chat)
reads the conversation and either asks the next question (at most 3) or stops with a scenario guess. A screenshot is
read by core.reader; the chat model sees its messages and strings (E10 split). An account in the image one character
off the account being paid triggers one confirmation question, which does not count towards the 3.

The story table is filled once, when the session concludes, for the staff report: the model reads each user message
(dialog.dien_bang), then the screenshot's story fields are merged in. The scenario comes from the chat model; the
table only supplies the evidence, the distribution and the missing fields shown in the report.

Every model call goes through _call with the app's limits (core.settings) and is logged in state["calls"]. A failed
call never ends the session without an answer: a failed chat turn concludes chua_du_can_cu (logged as a failure, and
named in the conclusion's loi_mo_hinh), an unread screenshot asks the user to describe it in words, a failed fill
skips that message, and a failed wording falls back to TEMPLATE (the verdict is the chat model's, never the writer's).
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from . import chat, dialog, llm, reader, settings
from .infer import GENERIC_CHECKS, Conclusion, choose_field, conclude, evidence, posterior
from .lookup import ten_khop_tu_xung as name_match
from .scenarios import Scenario
from .schema import FIELDS, empty_table, set_value
from .settings import call_args

MAX_QUESTIONS = chat.MAX_QUESTIONS
STATE_VERSION = 2  # a stored state without it (or older) comes from an earlier build and cannot be continued
CONFIRM = "__xac_nhan__"
IMAGE_TAG = " [ảnh]"
READING_KEYS = ("messages", "accounts", "phones", "links", "amounts")  # what the chat model sees of a screenshot
IMAGE_UNREAD = ("Mình chưa đọc được ảnh chụp màn hình bạn gửi. Bạn kể giúp mình bằng lời trong ảnh có gì nhé: ai "
                "nhắn, họ nói gì và vì sao cần chuyển tiền.")
IMAGE_UNREAD_THEN = "Mình chưa đọc được ảnh chụp màn hình bạn gửi; nếu được, bạn kể thêm bằng lời trong ảnh có gì nhé."
# The conclusion when the wording model fails: one fixed sentence per level, then the scenario's signs and checks.
TEMPLATE = {"giong_chieu_lua": "Tình huống của bạn giống chiêu lừa “{ten}”.",
            "giong_binh_thuong": "Tình huống của bạn giống một giao dịch bình thường ({ten}).",
            "chua_du_can_cu": "Mình chưa đủ căn cứ để nhận ra tình huống của bạn."}
# A receiver staff confirmed as a scam account never ends "giống giao dịch bình thường" (the floor); the conclusion
# opens with this sentence.
FLOOR_TEXT = "Tài khoản nhận này đã được nhân viên xác nhận là tài khoản lừa đảo."
# The same floor when the account-graph warning (M4, decided by the caller: graph_floor) holds for the session: an
# ordinary guess ends chua_du_can_cu. The conclusion is then a fixed sentence and GRAPH_FLOOR_CHECKS (no number,
# account or score), with no wording call: the model's chua_du_can_cu text ("not enough to tell, still missing ...")
# and the generic checks contradict "your story looks ordinary" and miss the reason. graph_floor returns the reason:
# GRAPH_FLOOR_ACCOUNT when the receiver is yellow from the account graph (its own saved reports share a clue with a
# red account's), which GRAPH_YELLOW_FLOOR_TEXT states; any other true value means a phone number or link of this
# session appears in a red account's reports, which says nothing about whose it is: GRAPH_FLOOR_TEXT.
GRAPH_FLOOR_TEXT = ("Câu chuyện của bạn giống một giao dịch bình thường, nhưng số điện thoại, đường link hoặc tài "
                    "khoản phụ trong câu chuyện của bạn có liên quan tới một tài khoản đã bị xác nhận lừa đảo, nên "
                    "bạn hãy kiểm tra thêm trước khi chuyển.")
GRAPH_YELLOW_FLOOR_TEXT = ("Câu chuyện của bạn giống một giao dịch bình thường, nhưng tài khoản này có liên quan tới một "
                           "tài khoản đã bị xác nhận lừa đảo (dùng chung số điện thoại, đường link hoặc tài khoản "
                           "phụ), nên bạn hãy kiểm tra thêm trước khi chuyển.")
GRAPH_FLOOR_ACCOUNT = "tai_khoan"
# The look-alike floor: an ordinary guess of a scenario with kho_phan_biet_voi (its file: from the story alone it
# cannot be told apart from that scam scenario, and the expected conclusion is chưa đủ căn cứ) ends chua_du_can_cu
# with its own fixed sentence and the scenario's own checks, no wording call. Applied after the two floors above.
# One sentence per such scenario (tests/test_look_alike_floor.py fails when one is missing).
LOOK_ALIKE_TEXT = {
    "bt_mua_online_nguoi_ban_moi": ("Câu chuyện của bạn giống mua hàng của một người bán mới. Phần lớn giao dịch như "
                                    "vậy là thật, nhưng chỉ qua lời kể mình không phân biệt được với chiêu lừa đặt "
                                    "cọc, nên bạn hãy kiểm tra thêm trước khi chuyển."),
}
GRAPH_FLOOR_CHECKS = ("Hỏi lại người nhận qua kênh bạn vẫn dùng, không qua số điện thoại hay đường link vừa được gửi",
                      GENERIC_CHECKS[1])
# Early stop (U2): the first press of "Dừng, tôi muốn chuyển" asks for one more answer (no model call, not in the
# history the chat model reads); a second press, or one after that answer, concludes from the chat model's latest
# guess. An ordinary guess is not trusted that early: it ends chua_du_can_cu. The conclusion opens with STOP_TEXT.
STOP_ASK = ("Bạn trả lời thêm giúp mình một câu nữa nhé, kết quả sẽ đáng tin hơn. Nếu vẫn muốn dừng, bạn bấm lại "
            "nút “Dừng, tôi muốn chuyển”.")
STOP_TEXT = "Bạn đã dừng sớm nên việc kiểm tra chưa đầy đủ."


def new_state(nhan_tai_khoan: str, loai_tai_khoan: str | None = None, ten_khop_tu_xung: str | None = None,
              so_tien: int | None = None) -> dict:
    t = set_value(empty_table(), "nhan_tai_khoan", nhan_tai_khoan, "tra_cuu", "nhãn tài khoản nhận")
    if loai_tai_khoan:
        t = set_value(t, "loai_tai_khoan", loai_tai_khoan, "tra_cuu", "loại tài khoản nhận")
    if ten_khop_tu_xung:
        t = set_value(t, "ten_khop_tu_xung", ten_khop_tu_xung, "tra_cuu", "so tên chủ tài khoản")
    return {"v": STATE_VERSION, "table": t, "asked": [], "guesses": [], "history": [], "done": False,
            "conclusion": None, "so_tien": so_tien, "pending": None, "confirm": None, "confirm_used": False, "calls": [],
            "co_anh": False,  # a screenshot was read; kept in the stored state, no step of the flow branches on it
            "reading": None, "image_fields": {}, "image_conflicts": [], "image_compared": False,
            "fill_log": [],  # per dien_bang call at the end: source, fields kept, fills dropped for a quote not in the message
            "floor": False,  # the verdict was raised to chua_du_can_cu because the receiver is a confirmed scam account
            "chat_saw": None,  # {"turns", "account"}: what the last chat call read (set in _next)
            # name match is worked out by code once tu_xung is known; a caller that knows it passes it in
            "auto_ten_khop": ten_khop_tu_xung is None and loai_tai_khoan is not None}


def is_current(state: dict) -> bool:
    return state.get("v") == STATE_VERSION


def _models(kind: str) -> list[str]:
    """The models a call of this kind tries, in order (settings.MODELS)."""
    return list(settings.MODELS[kind])


# After a local: model fails (not for an invalid reply: the server answered), every call skips local: models until
# down_until (epoch seconds), so a dead GPU does not cost each turn a timeout; then they are tried again.
LOCAL = {"down_until": 0.0}
_local_lock = threading.Lock()


def local_skipped_until() -> float | None:
    """When local: models are tried again (epoch seconds), or None if they are not being skipped."""
    until = LOCAL["down_until"]
    return until if until > time.time() else None


def _local_result(model: str, reason: str | None):
    if not model.startswith("local:"):
        return
    with _local_lock:
        if reason is None:
            LOCAL["down_until"] = 0.0
        elif reason != "invalid":
            LOCAL["down_until"] = time.time() + settings.LOCAL_SKIP_SECONDS


_usage_lock = threading.Lock()


def record(state, kind, model, r, failed, seconds):
    """One model call: model, the one that answered (None if none did), r its llm.Result. Kept in state["calls"] and
    appended to settings.USAGE_LOG with the time and the session id. Counts and names only: never text or accounts.
    Also used for the calls outside _call (the OCR cross-check here, Jev in core.jev)."""
    rec = {"kind": kind, "ok": model is not None, "model": model, "failed": failed,
           "tokens_in": r.tokens_in if r else 0, "tokens_out": r.tokens_out if r else 0,
           "seconds": round(seconds, 3), "usd": r.usd if r else 0.0}
    state["calls"].append(rec)
    line = json.dumps({"time": datetime.now().astimezone().isoformat(timespec="seconds"), "sid": state.get("sid"),
                       **rec}, ensure_ascii=False)
    with _usage_lock:
        path = Path(settings.USAGE_LOG)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _call(state: dict, kind: str, fn, result_of=lambda v: v):
    """One model call of this kind: fn(model, timeout=, retries=) for each model of the kind's chain in turn until one
    answers. local: models are skipped while LOCAL is set (unless the chain has nothing else). Only the last model
    tried gets the retries: before it, a failure moves on to the next model at once. Recorded (record): the model that
    answered (result_of(value) is its llm.Result) and the ones that failed or were skipped before it, with the reason.
    Raises llm.LLMError when none answered (recorded with ok False)."""
    failed, t0 = [], time.perf_counter()
    models = _models(kind)
    if local_skipped_until() is not None and any(not m.startswith("local:") for m in models):
        failed = [{"model": m, "reason": "skipped"} for m in models if m.startswith("local:")]
        models = [m for m in models if not m.startswith("local:")]
    for i, m in enumerate(models):
        limits = call_args(kind, m) | ({"retries": 0} if i < len(models) - 1 else {})
        try:
            v = fn(m, **limits)
        except Exception as e:  # LLMError, or an unexpected error in one provider's path: the next model
            reason = getattr(e, "reason", None) or f"error {type(e).__name__}"
            failed.append({"model": m, "reason": reason})
            _local_result(m, reason)
            continue
        _local_result(m, None)
        record(state, kind, m, result_of(v), failed, time.perf_counter() - t0)
        return v
    record(state, kind, None, None, failed, time.perf_counter() - t0)
    raise llm.LLMError(f"{kind}: no model answered", failed[-1]["reason"] if failed else "error")


def _account(state) -> str:
    t = state["table"]
    return chat.account_line(t["nhan_tai_khoan"], t["loai_tai_khoan"] or "khac", t["ten_khop_tu_xung"])


def _say(state, turn: dict) -> dict:
    state["history"].append({"role": "assistant", "text": turn["text"]})
    return {"role": "assistant", **turn}


def _next(state: dict, scen: dict[str, Scenario], graph_floor=None) -> dict:
    """The confirmation question if one is due, else one chat turn: ask, or conclude (graph_floor: see _conclude)."""
    if state["confirm"] and not state["confirm_used"]:
        state["confirm_used"], state["pending"] = True, CONFIRM
        return _say(state, {"kind": "xac_nhan", "text": state["confirm"]})
    asked = len(state["asked"])
    # what the last chat call read (core.jev sends Jev the same): the history so far and the account line, which the
    # table fill at the end may change (name match)
    state["chat_saw"] = {"turns": len(state["history"]), "account": _account(state)}
    try:
        r = _call(state, "chat", lambda m, **g: chat.ask_next(state["history"], scen, state["chat_saw"]["account"],
                                                              asked, state["reading"], model=m, **g))
        du_doan, q = r.parsed.du_doan, r.parsed.cau_hoi.strip()
    except llm.LLMError:  # no model gave a valid turn (logged as a failure): stop without a guess
        du_doan, q = chat.CHUA_DU, ""
    state["guesses"].append(du_doan)
    if q and asked < MAX_QUESTIONS:
        state["asked"].append(q)
        state["pending"] = None
        return _say(state, {"kind": "cau_hoi", "text": q, "du_doan": du_doan})
    return _conclude(state, scen, du_doan, graph_floor=graph_floor)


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
    """Fill the story table from the user's messages, then the screenshot. settings.TABLE_FILL per_message: one call
    per user message (in parallel, applied in order; a message whose fill failed is skipped, fill_log loi); whole: one
    call over the whole conversation (T1), each fill's source the message its quote is in."""
    if settings.TABLE_FILL == "whole":
        _fill_whole(state)
    else:
        _fill_per_message(state)
    _merge_image(state)
    _name_match(state)


def _source(i: int) -> str:
    return "tin_mo_dau" if i == 0 else "tra_loi"


def _fill_per_message(state: dict):
    msgs = [(i, m["text"].removesuffix(IMAGE_TAG)) for i, m in enumerate(state["history"]) if m["role"] == "user"]
    msgs = [(i, text) for i, text in msgs if text.strip()]

    def fill(msg):
        i, text = msg
        try:
            return _call(state, "dien_bang", lambda m, **g: dialog.dien_bang(text, None, state["history"][:i], model=m,
                                                                             **g), lambda v: v[1])
        except llm.LLMError:
            return None

    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(fill, msgs))
    for (i, _), res in zip(msgs, results):
        if res is None:
            state["fill_log"].append({"nguon": _source(i), "dien": 0, "bo": 0, "loi": True})
            continue
        fills, _, dropped = res
        apply_fills(state, fills, _source(i))
        state["fill_log"].append({"nguon": _source(i), "dien": len(fills), "bo": dropped})


def _fill_whole(state: dict):
    conv = [{"role": m["role"], "text": m["text"].removesuffix(IMAGE_TAG) if m["role"] == "user" else m["text"]}
            for m in state["history"]]
    try:
        fills, _, dropped = _call(state, "dien_bang", lambda m, **g: dialog.dien_bang_ca_cuoc(conv, model=m, **g),
                                  lambda v: v[1])
    except llm.LLMError:
        state["fill_log"].append({"nguon": "ca_cuoc", "dien": 0, "bo": 0, "loi": True})
        return
    for f in sorted(fills, key=lambda f: f["tin"]):  # in message order, as per_message applies them
        apply_fills(state, [f], _source(f["tin"]))
    state["fill_log"].append({"nguon": "ca_cuoc", "dien": len(fills), "bo": dropped})


def template_conclusion(c: Conclusion, ten: str) -> str:
    """The conclusion text without a model: TEMPLATE for the level, the usual signs of the kind of situation (not for
    giong_binh_thuong, where they would read as found in this story), two things to check."""
    parts = [TEMPLATE[c.muc].format(ten=ten)]
    if c.dau_hieu and c.muc != "giong_binh_thuong":
        parts.append("Dấu hiệu thường gặp của kiểu tình huống này: " + "; ".join(c.dau_hieu) + ".")
    if c.viec_can_kiem_tra:
        parts.append("Trước khi chuyển, bạn nên: " + "; ".join(c.viec_can_kiem_tra[:2]) + ".")
    return " ".join(parts)


def early_verdict(guesses: list[str], scen: dict[str, Scenario]) -> str:
    """The verdict of an early stop from the chat model's guesses so far: its latest guess if it is a scam scenario
    (giong_chieu_lua), else chua_du_can_cu (an ordinary guess, chua_du, or no guess yet)."""
    g = guesses[-1] if guesses else chat.CHUA_DU
    return "giong_chieu_lua" if g in scen and scen[g].nhom == "lua_dao" else chat.CHUA_DU


def stop(state: dict, scen: dict[str, Scenario], graph_floor=None) -> dict:
    """The customer pressed "Dừng, tôi muốn chuyển": the first time, ask for one more answer; after that, conclude
    now from the latest guess (no chat call)."""
    if state["done"]:
        raise ValueError("session already concluded")
    if not state.get("stop_asked"):
        state["stop_asked"] = True
        return {"role": "assistant", "kind": "xin_them", "text": STOP_ASK}
    guesses = state["guesses"]
    return _conclude(state, scen, guesses[-1] if guesses else chat.CHUA_DU, early=True, graph_floor=graph_floor)


def look_alike(muc: str, du_doan: str, scen: dict[str, Scenario]) -> str | None:
    """The look-alike floor's scam scenario (kho_phan_biet_voi) when it applies to this verdict, else None: an
    ordinary verdict from the chat model's guess of a scenario that carries the key."""
    return scen[du_doan].kho_phan_biet_voi if muc == "giong_binh_thuong" and du_doan in scen else None


def _conclude(state: dict, scen: dict[str, Scenario], du_doan: str, early: bool = False, graph_floor=None) -> dict:
    """The verdict is the last guess, fixed before any model call here; the table fill and the wording only add to
    it (a failure there is logged and replaced, see the module docstring). Floors, in this order, each on a verdict
    still giong_binh_thuong: an ordinary guess for a receiver staff confirmed as a scam account ends chua_du_can_cu,
    and the text opens with FLOOR_TEXT; so does an ordinary guess while graph_floor(state) is true (the caller's
    account-graph warning for this session, asked only then): the text is GRAPH_FLOOR_TEXT or GRAPH_YELLOW_FLOOR_TEXT
    and the checks GRAPH_FLOOR_CHECKS, with no wording call (the table is still filled, for staff), and san_do_thi in
    the conclusion; then the look-alike floor (look_alike): LOOK_ALIKE_TEXT and the guessed scenario's own checks, no
    wording call, and san_kho_phan_biet (the scam scenario's id) in the conclusion, whose scenario stays the model's
    guess. The conclusion keeps the chat model's guess (du_doan). early: the customer stopped the questions (stop), so
    the verdict is early_verdict (never giong_binh_thuong, so no floor applies) and the text opens with STOP_TEXT."""
    if early:
        muc = early_verdict([du_doan], scen)
    elif du_doan == chat.CHUA_DU:
        muc = chat.CHUA_DU
    else:
        muc = "giong_chieu_lua" if scen[du_doan].nhom == "lua_dao" else "giong_binh_thuong"
    if muc == "giong_binh_thuong" and state["table"]["nhan_tai_khoan"] == "da_xac_nhan":
        muc, state["floor"] = chat.CHUA_DU, True
    graph = graph_floor(state) if muc == "giong_binh_thuong" and graph_floor is not None else None
    if graph:
        muc = chat.CHUA_DU
    similar = look_alike(muc, du_doan, scen)
    if similar:
        muc = chat.CHUA_DU
    fill_table(state)
    t = state["table"]
    base = conclude(t, scen)  # from the table: the distribution and the runner-up for the evidence
    if similar:  # the model's own scenario stays; its signs describe an ordinary shop, so none are listed
        top, signs, checks, missing = du_doan, [], list(scen[du_doan].viec_can_kiem_tra), []
    elif muc == chat.CHUA_DU:
        top, signs, checks = base.top, [], list(GRAPH_FLOOR_CHECKS if graph else GENERIC_CHECKS)
        _, gains = choose_field(t, [], scen, posterior(t, scen))
        missing = sorted(gains, key=gains.get, reverse=True)[:3]
    else:
        s = scen[du_doan]
        top, signs, checks, missing = du_doan, list(s.dau_hieu), list(s.viec_can_kiem_tra), []
    second = next(k for k in base.phan_phoi if k != top)
    c = Conclusion(muc, top, base.phan_phoi.get(top, 0.0), base.phan_phoi, signs, checks,
                   evidence(t, top, second, scen), missing)
    ten = scen[top].ten
    if graph:  # fixed words only (see GRAPH_FLOOR_TEXT); never with early (an early stop is never ordinary)
        text = GRAPH_YELLOW_FLOOR_TEXT if graph == GRAPH_FLOOR_ACCOUNT else GRAPH_FLOOR_TEXT
    elif similar:
        text = LOOK_ALIKE_TEXT[du_doan]
    else:
        try:
            text = _call(state, "ket_luan", lambda m, **g: dialog.viet_ket_luan(c, ten, t, model=m, **g)).text
        except llm.LLMError:
            text = template_conclusion(c, ten)
    if state["floor"]:
        text = f"{FLOOR_TEXT} {text}"
    if early:
        text = f"{STOP_TEXT} {text}"
    state["done"], state["pending"] = True, None
    # model calls that failed (the OCR cross-check is optional: without it the reading stands as the model read it)
    failed = list(dict.fromkeys(x["kind"] for x in state["calls"] if not x["ok"] and x["kind"] != "ocr"))
    state["conclusion"] = {**asdict(c), "ten": ten, "nhom": scen[top].nhom, "loi": text, "loi_mo_hinh": failed,
                           "dung_som": early, "du_doan": du_doan, "san_do_thi": bool(graph),
                           "san_kho_phan_biet": similar}
    return _say(state, {"kind": "ket_luan", "text": text, "conclusion": state["conclusion"]})


# ---------------------------------------------------------------- turns
def chat_reading(out: dict, repairs: dict) -> dict:
    """What the chat model sees of a screenshot (READING_KEYS of the reader's JSON, E10 split), with the numbers the
    OCR cross-check repaired (repairs: {type: {number read, normalised: number repaired}}) replaced in place; the shape
    stays the one the experiments sent."""
    reading = {k: out.get(k, []) for k in READING_KEYS}
    acc, ph = repairs.get("account", {}), repairs.get("phone", {})
    if acc:
        reading["accounts"] = [{**a, "number": acc.get(reader.norm("account", a.get("number") or ""), a.get("number"))}
                               for a in reading["accounts"]]
    if ph:
        reading["phones"] = [ph.get(reader.norm("phone", p), p) for p in reading["phones"]]
    return reading


def add_image(state: dict, image: bytes) -> dict:
    """Read a chat screenshot: keep its messages and strings for the chat model and its story fields for the end.
    An account in the image one character off the account being paid goes to khong_chac (an E1 finding: that is
    usually a misread, not a contradiction) and triggers the one confirmation question. Raises llm.LLMError, state
    untouched, when no reader model answered. With OCR_URL set, the numbers the OCR cross-check repaired replace the
    ones read, for the chat model and the table alike; the OCR call is recorded as kind ocr."""
    repairs = {}

    def ocr_report(reason, seconds, fixed):
        repairs.update(fixed)
        failed = [] if reason is None else [{"model": "ocr", "reason": reason}]
        record(state, "ocr", "ocr" if reason is None else None, None, failed, seconds)

    fields, strings, unsure, results = reader.read_screenshot(
        image, call=lambda fn: _call(state, "reader", fn, lambda rd: rd.result), ocr_report=ocr_report)
    out = (results[0].output or {}) if results else {}
    state["co_anh"] = True
    state["reading"] = chat_reading(out, repairs)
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
            "mau_thuan": list(state["image_conflicts"]), "ocr_sua": repairs}


def start(state: dict, scen: dict[str, Scenario], opening: str | None = None, graph_floor=None) -> dict:
    """With an opening message: it is not a question; the first chat turn follows. Without one: the fixed opening
    question, no model call; it is not in the history and does not count, so the user's reply is the opening message
    and the first chat prompt is the one the experiments sent."""
    t0 = time.perf_counter()
    if not (opening and opening.strip()):
        return {"role": "assistant", "kind": "mo_dau", "text": chat.OPENING_QUESTION, "seconds": 0.0}
    state["history"].append({"role": "user", "text": opening})
    turn = _next(state, scen, graph_floor)
    turn["seconds"] = round(time.perf_counter() - t0, 3)
    return turn


def answer(state: dict, scen: dict[str, Scenario], text: str, image: bytes | None = None, graph_floor=None) -> dict:
    """One user message (text and/or image), then ask or conclude. The answer to the confirmation question resolves
    the uncertain account and costs no question. A screenshot no model could read: with text, the turn goes on as
    text only and the reply starts with IMAGE_UNREAD_THEN; without text, the reply is IMAGE_UNREAD and nothing else
    happens (no model call, nothing in the history)."""
    if state["done"]:
        raise ValueError("session already concluded")
    t0 = time.perf_counter()
    image_info, unread = None, False
    if image:
        try:
            image_info = add_image(state, image)
        except llm.LLMError:
            unread = True
    if unread and not text.strip():
        return {"role": "assistant", "kind": "doc_anh_loi", "text": IMAGE_UNREAD,
                "seconds": round(time.perf_counter() - t0, 3)}
    state["history"].append({"role": "user", "text": (text + IMAGE_TAG if image_info else text).strip()})
    if state["pending"] == CONFIRM:
        state["table"]["khong_chac"] = [k for k in state["table"]["khong_chac"] if k != "chuoi:account"]
        state["confirm"], state["pending"] = None, None
    turn = _next(state, scen, graph_floor)
    if unread:  # the history keeps the model's text alone, as the chat model would see it
        turn["text"] = f"{IMAGE_UNREAD_THEN} {turn['text']}"
    turn["seconds"] = round(time.perf_counter() - t0, 3)
    if image_info:
        turn["doc_anh"] = image_info
    return turn


__all__ = ["new_state", "start", "answer", "stop", "fill_table", "MAX_QUESTIONS"]
