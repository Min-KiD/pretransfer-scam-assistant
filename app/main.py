"""FastAPI backend and the static web pages.

    uvicorn app.main:app   (or ./run_app.sh)

Routes (every one needs the login cookie except /healthz, /login, /logout, / and the static files under /web; staff
routes need the admin login):
  customer  POST /transfer/check, /transfer/skip, /transfer/done; GET /demo/accounts; POST /sessions,
            /sessions/{sid}/messages, /sessions/{sid}/stop, /sessions/{sid}/decision
  staff     GET /staff/clusters, /staff/queue, /staff/abandoned, /staff/reports/{rid}, /staff/skips;
            POST /staff/accounts/{so_tk}/label, /staff/reset
  login     POST /login; GET /logout, /me
  pages     GET /, /web/index.html (logged in); /web/staff.html, /web/staff-reports.html, /web/staff-approvals.html,
            /web/staff-groups.html (admin); the rest of web/ (StaticFiles)
  health    GET /healthz
"""
from __future__ import annotations

import logging
import mimetypes
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core import jev, ocr_check, settings
from core import session as S
from core.lookup import CHAT, WARNING, normalise_account
from core.scenarios import load
from core.schema import labelled
from e7.service import (
    GRAPH_WARNING,
    SESSION_GRAPH_WARNING,
    apply_report_label,
    build_staff_clusters,
    extract_backup_accounts,
    extract_clues_from_text,
    is_graph_yellow,
    light_yellow_reporters,
    normalise_backup_accounts,
    on_transfer_recorded,
    precomputed_account_risk,
    promote_related_accounts,
    reconcile_auto_yellow_accounts,
    session_warning,
    start_graph_runtime,
    stop_graph_runtime,
)

from . import auth
from . import world as W
from .db import DB
from .seed import seed


@asynccontextmanager
async def lifespan(_app):
    """At start: no login settings, no start (an open staff page by accident); a scenario file with a problem, no
    start either (core.scenarios.load leaves the file out, and the chat prompt would then differ from the one the
    experiments measured; each problem is logged first); then the models each kind of call uses (names only, never a
    key), once, in uvicorn's log."""
    log = logging.getLogger("uvicorn.error")
    missing = auth.missing_settings()
    if missing:
        raise RuntimeError(f"{', '.join(missing)} not set (environment or .env): the app does not start without login")
    if SCEN_ISSUES:
        for issue in SCEN_ISSUES:
            log.error("scenario file: %s", issue)
        raise RuntimeError(f"{len(SCEN_ISSUES)} problem(s) in scenarios/: the app does not start (see the log above)")
    log.info("models: chat %s; reader %s; writer %s", *(",".join(S._models(k)) for k in ("chat", "reader", "ket_luan")))
    try:
        rt = start_graph_runtime(db)
        log.info("graph: model %s (edges=%d)", rt.scorer.model_version, len(rt.graph.export_edges_rows(time.time())))
    except Exception:
        log.warning("graph: the graph runtime did not start; the customer flow runs without it", exc_info=True)
    try:
        yield
    finally:
        stop_graph_runtime(db)


app = FastAPI(title="Trợ lý hỏi lại trước khi chuyển tiền", lifespan=lifespan)
SCEN, SCEN_ISSUES = load()
db = DB()
WEB = Path(__file__).resolve().parent.parent / "web"
mimetypes.add_type("font/ttf", ".ttf")  # web/fonts: the slim image has no MIME table, so .ttf would be text/plain
DEMO_ACCOUNTS = W.examples(W.read_world())  # the page's list of demo accounts (U3b), from the demo world's file


def scen_names() -> dict:
    return {k: v.ten for k, v in SCEN.items()}


class TransferIn(BaseModel):
    so_tk: str
    so_tien: int


# Input limits, past which a request is refused before any model call. MAX_TEXT_CHARS bounds every free text a
# customer sends to the paid models (the opening message, each chat message): the longest customer message in the tree
# is under 400 characters (sim/cases*/ openings, web/samples/tryouts.json stories and answers), so no real answer
# comes near it. A bank account number has at most 19 digits; MAX_ACCOUNT_DIGITS leaves room for typing mistakes the
# lookup then reports as a new account.
MAX_TEXT_CHARS = 2000
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_ACCOUNT_DIGITS = 30
TEXT_TOO_LONG = "Tin nhắn dài quá. Bạn viết ngắn lại, tối đa 2.000 ký tự, giúp mình nhé."
IMAGE_TYPE_TEXT = "Mình chỉ đọc được ảnh PNG, JPEG hoặc WebP. Bạn gửi lại ảnh chụp màn hình giúp mình nhé."
ACCOUNT_TOO_LONG = "Số tài khoản dài quá, bạn kiểm tra lại giúp mình nhé."
AMOUNT_TEXT = "Số tiền chuyển cần lớn hơn 0 đồng."
AMOUNT_TOO_BIG = "Số tiền chuyển lớn quá, bạn kiểm tra lại giúp mình nhé."
MAX_AMOUNT = 10**15  # đồng; far above any transfer, and inside SQLite's 64-bit integer


def _account_number(so_tk_raw: str) -> str:
    """The account number's digits; 400 when there are none or too many (_receiver, so every /transfer route, and
    POST /sessions)."""
    so_tk = normalise_account(so_tk_raw)
    if not so_tk:
        raise HTTPException(400, "số tài khoản trống")
    if len(so_tk) > MAX_ACCOUNT_DIGITS:
        raise HTTPException(400, ACCOUNT_TOO_LONG)
    return so_tk


def _check_amount(so_tien: int):
    if so_tien <= 0:
        raise HTTPException(400, AMOUNT_TEXT)
    if so_tien > MAX_AMOUNT:
        raise HTTPException(400, AMOUNT_TOO_BIG)


def _check_text(text: str | None):
    if text and len(text) > MAX_TEXT_CHARS:
        raise HTTPException(413, TEXT_TOO_LONG)


# Light yellow (U2, e7/service.py): giong_chieu_lua sessions about the account from one customer so far. That customer
# gets their own sentence; others get a neutral reminder with the chat open (settings.LIGHT_YELLOW_OTHERS = nhac_nhe,
# the default) or nothing (khong). Never the yellow band nor "đang bị báo cáo": that needs 2 different customers.
LIGHT_YELLOW_TEXT = "Lần trước bạn kiểm tra, giao dịch tới tài khoản này có dấu hiệu giống chiêu lừa."
LIGHT_YELLOW_OTHERS_TEXT = ("Tài khoản này có một lượt kiểm tra đáng chú ý. Mình hỏi nhanh vài câu trước khi bạn "
                            "chuyển nhé.")
# The invitation to check a new receiver: "the first time" only when this customer never paid it (a skipped check
# records a transfer, and the receiver's facts then say "Bạn đã chuyển cho tài khoản này N lần.").
INVITE_FIRST = "Lần đầu chuyển cho người này. Kiểm tra nhanh vài câu?"
INVITE = "Kiểm tra nhanh vài câu?"


def light_yellow_view(own: bool) -> dict:
    """The one place deciding what the receiver view adds for a light-yellow account. own: this customer made one of
    its reports (khach_da_bao, which picks the sentence). vang_nhat true is level 1 for "Không nhắc lại" (muc_of):
    canh_bao "vang_nhat" (a light band) for the reporter, none for others, never "vang"."""
    if own:
        return {"vang_nhat": True, "khach_da_bao": True, "canh_bao": "vang_nhat", "tro_chuyen": "bat_luon",
                "loi_vang_nhat": LIGHT_YELLOW_TEXT}
    if settings.LIGHT_YELLOW_OTHERS == "nhac_nhe":
        return {"vang_nhat": True, "khach_da_bao": False, "canh_bao": None, "tro_chuyen": "bat_luon",
                "loi_vang_nhat": LIGHT_YELLOW_OTHERS_TEXT}
    return {}


def _receiver(so_tk_raw: str, khach: str) -> dict:
    """What the customer `khach` is shown about a receiver before paying; a skip records the same label and warning."""
    so_tk = _account_number(so_tk_raw)
    acc = db.account(so_tk) or {"so_tk": so_tk, "ngan_hang": None, "chu_tk": None, "loai": None, "nhan": "moi"}
    graph = is_graph_yellow(acc)  # yellow from the account graph (M4): its own sentence, not "being reported"
    out = {"so_tk": so_tk, "ngan_hang": acc["ngan_hang"], "chu_tk": acc["chu_tk"], "loai": acc["loai"],
           "nhan": acc["nhan"], "canh_bao": WARNING[acc["nhan"]], "tro_chuyen": CHAT[acc["nhan"]],
           "loi_moi": None,
           "do_thi": graph, "loi_do_thi": GRAPH_WARNING if graph else None, "vang_nhat": False,
           "khach_da_bao": False}
    reporters = light_yellow_reporters(db, so_tk)
    if reporters:
        out |= light_yellow_view(f"khach:{khach}" in reporters)
    # U3b: facts about the receiver, shown only (they never soften a warning); and "familiar" per customer
    # (app/world.py familiar(): paid in the world's history or after the customer's own clean check), unless light
    # yellow.
    out["ho_so"] = W.profile(db, so_tk, khach)
    if acc["nhan"] == "moi":
        out["loi_moi"] = INVITE if out["ho_so"]["ban_da_chuyen"] else INVITE_FIRST
    out["quen_voi_khach"] = acc["nhan"] == "moi" and not out["vang_nhat"] and W.familiar(db, so_tk, khach)
    if out["quen_voi_khach"]:
        out |= {"tro_chuyen": "khong", "loi_moi": None}
    return out


def muc_of(view: dict) -> int:
    """How bad a receiver looks to the customer, for "Không nhắc lại": new 0, the customer's own light yellow (U2,
    field `vang_nhat` of the view) 1, yellow 2, red 3."""
    return {"do": 3, "vang": 2}.get(view["canh_bao"], 1 if view.get("vang_nhat") else 0)


@app.post("/transfer/check")
def transfer_check(body: TransferIn, user: dict = Depends(auth.current_user)):
    _check_amount(body.so_tien)
    view = _receiver(body.so_tk, user["ten"])
    # "Không nhắc lại với tài khoản này" (U1), per customer: offered for new and yellow receivers, never red; while it
    # holds the page shows one quiet line; it ends by itself once the receiver looks worse than when it was ticked.
    view["co_the_khong_nhac"] = view["tro_chuyen"] != "khong" and view["canh_bao"] != "do"
    mark = db.no_remind(user["ten"], view["so_tk"])
    if mark and muc_of(view) > mark["muc"]:
        db.delete_no_remind(user["ten"], view["so_tk"])
        mark = None
    view["khong_nhac"] = mark is not None and view["co_the_khong_nhac"]
    return view


class SkipIn(BaseModel):
    so_tk: str
    so_tien: int
    khong_nhac: bool = False  # "Không nhắc lại với tài khoản này" ticked (never kept for a red receiver)


@app.post("/transfer/skip")
def transfer_skip(body: SkipIn, user: dict = Depends(auth.current_user)):
    """The customer transfers without the check (the transfer itself is a mock): recorded for staff with the
    receiver's label at that moment. A skip never changes a label."""
    _check_amount(body.so_tien)
    view = _receiver(body.so_tk, user["ten"])
    if view["tro_chuyen"] == "khong":
        raise HTTPException(400, "Người nhận quen không có bước kiểm tra để bỏ qua.")
    db.add_skip(user["ten"], view["so_tk"], view["nhan"], view["canh_bao"], body.so_tien)
    sender = W.own_account(db, user["ten"])
    db.add_transfer(sender, view["so_tk"], body.so_tien, nguon=W.SKIP)  # never familiar
    _graph_hears_transfer(sender, view["so_tk"], body.so_tien)
    keep = body.khong_nhac and view["canh_bao"] != "do"
    if keep:
        db.set_no_remind(user["ten"], view["so_tk"], muc_of(view))
    return {"da_ghi": True, "khong_nhac": keep}


@app.post("/transfer/done")
def transfer_done(body: TransferIn, user: dict = Depends(auth.current_user)):
    """A (mock) transfer the page completed: to a familiar receiver, or "Vẫn chuyển" after the check. Recorded with
    where it came from (U3b, app/world.py): the customer's latest "Vẫn chuyển" on a check about this receiver not yet
    paid; else a receiver already familiar; else other. Only the first, with verdict giong_binh_thuong, makes the
    receiver familiar next time."""
    _check_amount(body.so_tien)
    view = _receiver(body.so_tk, user["ten"])
    nguon, phien = W.OTHER, None
    s = db.go_ahead(user["ten"], view["so_tk"])
    if s:
        nguon, phien = W.AFTER_NORMAL if s["muc"] == "giong_binh_thuong" else W.AFTER_WARNING, s["session_id"]
    elif view["tro_chuyen"] == "khong":
        nguon = W.TO_FAMILIAR
    sender = W.own_account(db, user["ten"])
    db.add_transfer(sender, view["so_tk"], body.so_tien, nguon=nguon, phien=phien)
    _graph_hears_transfer(sender, view["so_tk"], body.so_tien)
    return {"da_ghi": True, "nguon": nguon}


@app.get("/demo/accounts", dependencies=[Depends(auth.current_user)])
def demo_accounts():
    """The page's "Tài khoản thử" list: the hand-made yellow and red accounts, then one demo-world account per
    behaviour, each with what to expect."""
    return DEMO_ACCOUNTS


class SessionIn(BaseModel):
    so_tk: str
    so_tien: int
    tin_mo_dau: str | None = None
    # Whether the account holder's name matches who the other side says they are (the chat prompt's account line).
    # Absent: "chưa rõ có khớp", the condition the app was measured under (EXPERIMENTS.md, E17). No UI sets it yet; the
    # field stays so a caller that knows the match can pass it (tests/test_api.py sets it).
    ten_khop: Literal["co", "khong"] | None = None


def _call_view(c: dict) -> dict:
    """One model call for "Xem chi tiết kỹ thuật": the kind, the model that answered (None: none did), the ones that
    failed or were skipped before it with a short reason, and the seconds. Names and codes only (core.session.record)."""
    return {"loai": c["kind"], "mo_hinh": c["model"], "du_phong_sau": c["failed"], "giay": c["seconds"]}


def _turn_out(sid: str, turn: dict, state: dict, since: int) -> dict:
    """since: how many model calls the session had before this turn; the ones after it are this turn's ky_thuat.
    These fields reach every customer's browser. ket_luan also fills the visible result card; the rest of it (the
    conclusion's scenario, evidence and the model's own guess), the chat model's running guess (vi_sao), the screenshot
    reading (doc_anh) and the models that answered (ky_thuat) are shown only under the demo's "Xem chi tiết kỹ thuật"
    switch, which hides them but does not withhold them. In production they would stay on the staff side."""
    out = {"session_id": sid, "text": turn["text"], "kind": turn["kind"], "done": state["done"],
           "so_cau_da_hoi": len(state["asked"]), "ten_kich_ban": scen_names(),
           "ky_thuat": [_call_view(c) for c in state["calls"][since:]]}
    if turn["kind"] == "cau_hoi":  # the chat model's current guess (free asking: no field, no entropy)
        g = turn["du_doan"]
        out["vi_sao"] = {"du_doan": g, "ten": SCEN[g].ten if g in SCEN else "chưa đủ căn cứ"}
    elif turn["kind"] == "xac_nhan":
        out["vi_sao"] = {"truong": "xac_nhan_so_tai_khoan", "y_nghia": "Ảnh và số đang nhập lệch một ký tự; câu xác "
                         "nhận này không tính vào 3 câu hỏi", "loi_ich": {}}
    elif turn["kind"] == "ket_luan":
        c = state["conclusion"]
        out["ket_luan"] = {k: c[k] for k in ("muc", "top", "ten", "nhom", "top_p", "dau_hieu", "viec_can_kiem_tra",
                                             "can_cu", "thieu")}
        out["ket_luan"] |= {"du_doan": c.get("du_doan"), "san_do_thi": bool(c.get("san_do_thi")),  # for ky_thuat
                            "san_kho_phan_biet": c.get("san_kho_phan_biet")}
    if "doc_anh" in turn:
        out["doc_anh"] = turn["doc_anh"]
    return out


def _session_clues(so_tk: str, state: dict, texts: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Phone numbers, link domains and secondary/backup bank accounts from screenshot strings and chat text."""
    extracted = state["table"]["chuoi_trich"]
    phones = set(extracted.get("phone", ()))
    domains = set(extracted.get("link", ()))
    own = [state["tk_khach"]] if state.get("tk_khach") else []
    backups = set(normalise_backup_accounts(extracted.get("account", ()), exclude_account=so_tk,
                                            exclude_phones=phones, exclude_accounts=own))
    for t in texts:
        p, d = extract_clues_from_text(t, exclude_account=so_tk)
        phones.update(p)
        domains.update(d)
        backups.update(extract_backup_accounts(t, exclude_account=so_tk, exclude_phones=phones, exclude_accounts=own))
    return sorted(phones), sorted(domains), sorted(a for a in backups if a not in phones)


def _graph_hears_transfer(sender: str, receiver: str, amount: int) -> None:
    """Tell the graph about a recorded transfer. A failure of the graph never fails the request: it is logged, and the
    next load of the graph reads the transfer from the database."""
    try:
        on_transfer_recorded(db, sender, receiver, amount)
    except Exception:
        logging.getLogger("uvicorn.error").warning("graph: the transfer was recorded but the graph missed it",
                                                   exc_info=True)


def _graph_warning(so_tk: str, state: dict, texts: list[str]) -> bool:
    """Graph warning for this session only: one live row scored in RAM; the warning writes no label and no report.
    A failure of the graph never fails the customer's request: it is logged and there is no graph warning."""
    phones, domains, backups = _session_clues(so_tk, state, texts)
    try:
        warn = session_warning(db, so_tk, phones, domains, backups)
    except Exception:
        logging.getLogger("uvicorn.error").warning("graph: the session warning failed; none shown", exc_info=True)
        return False
    if warn:
        state["do_thi_da_canh_bao"] = True
    return warn


def _with_graph_warning(out: dict, warn: bool) -> dict:
    """The customer gets a boolean and one fixed sentence, never the clue, the other account or a score."""
    out["canh_bao_do_thi"] = warn
    out["loi_do_thi"] = SESSION_GRAPH_WARNING if warn else None
    return out


def _graph_floor(so_tk: str):
    """For core.session's conclusion (asked only on an ordinary guess): the account-graph warning holds for this
    session if the receiver is yellow from the account graph (S.GRAPH_FLOOR_ACCOUNT), or if it was shown at an earlier
    turn or holds now with every clue of the session, the last message and screenshot included ("phien"). Yellow from
    customers' reports and light yellow do not count. The verdict then ends chua_du_can_cu with the sentence for that
    reason (core.session.GRAPH_YELLOW_FLOOR_TEXT, GRAPH_FLOOR_TEXT); None: it does not hold."""
    def holds(state: dict) -> str | None:
        if is_graph_yellow(db.account(so_tk)):
            return S.GRAPH_FLOOR_ACCOUNT
        texts = [m["text"] for m in state["history"] if m["role"] == "user"]
        return "phien" if state.get("do_thi_da_canh_bao") or _graph_warning(so_tk, state, texts) else None
    return holds


# New sessions per visitor IP in the last hour (settings.SESSIONS_PER_IP_HOUR). In memory: a restart forgets it.
IP_STARTS: dict[str, deque] = defaultdict(deque)
_ip_lock = threading.Lock()
LIMIT_TEXT = "Bạn đã bắt đầu nhiều lượt kiểm tra trong một giờ qua. Bạn thử lại sau ít phút nhé."


def _ip(request: Request) -> str:
    return request.client.host if request.client else ""


def _may_start(ip: str) -> bool:
    limit = settings.SESSIONS_PER_IP_HOUR
    if limit <= 0:
        return True
    now = time.time()
    with _ip_lock:
        if len(IP_STARTS) > 10000:  # drop visitors with no start in the last hour
            for k in [k for k, q in IP_STARTS.items() if not q or q[-1] <= now - 3600]:
                del IP_STARTS[k]
        q = IP_STARTS[ip]
        while q and q[0] <= now - 3600:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True


@app.post("/sessions")
def create_session(body: SessionIn, request: Request, user: dict = Depends(auth.current_user)):
    so_tk = _account_number(body.so_tk)
    _check_amount(body.so_tien)
    _check_text(body.tin_mo_dau)
    if not _may_start(_ip(request)):
        raise HTTPException(429, LIMIT_TEXT)
    acc = db.account(so_tk) or {"nhan": "moi", "loai": None}
    state = S.new_state(acc["nhan"], acc["loai"], body.ten_khop, body.so_tien)
    sid = uuid.uuid4().hex[:12]
    state["so_tk"], state["sid"] = so_tk, sid  # sid: the usage log's session id
    state["tk_khach"] = db.own_account(user["ten"])  # the customer's own account: never read as a backup account
    turn = S.start(state, SCEN, body.tin_mo_dau, graph_floor=_graph_floor(so_tk))
    if body.tin_mo_dau:  # rows are written once the turn has an answer, so a retried request leaves no duplicate
        db.add_message(sid, "user", body.tin_mo_dau)
    db.add_message(sid, "assistant", turn["text"])
    warn = _graph_warning(so_tk, state, [body.tin_mo_dau or ""])
    db.save_session(sid, so_tk, body.so_tien, state, khach=user["ten"])
    _save_report(sid, so_tk, body.so_tien, state)
    return _with_graph_warning(_turn_out(sid, turn, state, 0), warn)


def _session(sid: str) -> dict:
    row = db.session(sid)
    if not row:
        raise HTTPException(404, "không có phiên này")
    if not S.is_current(row["state"]):
        raise HTTPException(409, "Phiên này được tạo từ phiên bản cũ của ứng dụng, bạn bắt đầu lại giúp mình nhé.")
    return row


def own_session(sid: str, user: dict = Depends(auth.current_user)) -> None:
    """A customer reaches only their own sessions: another customer's answers 404, as an unknown one does. Sessions
    from before U1 (khach NULL) belong to nobody."""
    row = db.session(sid)
    if row and row["khach"] is not None and row["khach"] != user["ten"]:
        raise HTTPException(404, "không có phiên này")


# One turn at a time per session: two requests on one session (a double click, a retried request) would each read the
# state, call the models and save, and the later save would wipe the earlier turn. The app runs one uvicorn worker
# (Dockerfile: --workers 1), so an in-process lock per session id is enough; several workers would need a version check
# in DB.save_session instead. A second request waits for the first, then reads the state it saved. One small lock per
# session id the process has served (new sessions are rate-limited per IP, SESSIONS_PER_IP_HOUR).
_TURN_LOCKS: dict[str, threading.Lock] = {}
_turn_locks_lock = threading.Lock()


@contextmanager
def _one_turn(sid: str):
    with _turn_locks_lock:
        lock = _TURN_LOCKS.setdefault(sid, threading.Lock())
    with lock:
        yield


def _is_image(data: bytes) -> bool:
    """A PNG, JPEG or WebP file by its first bytes (what the screenshot reader is sent; core.llm.mime_of names it)."""
    return data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")) or (data[:4] == b"RIFF" and data[8:12] == b"WEBP")


@app.post("/sessions/{sid}/messages", dependencies=[Depends(own_session)])
def post_message(sid: str, text: str = Form(""), image: UploadFile | None = File(None)):
    """A plain def: FastAPI runs it in its thread pool, so a turn waiting on a model does not block other requests.
    Refused before any model call: text over MAX_TEXT_CHARS (413), an image over MAX_IMAGE_BYTES (413, at most one
    byte past the limit is read) or not a PNG, JPEG or WebP file (415)."""
    _check_text(text)
    data = image.file.read(MAX_IMAGE_BYTES + 1) if image is not None else None
    if data and len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "ảnh quá 8 MB")
    if data and not _is_image(data):
        raise HTTPException(415, IMAGE_TYPE_TEXT)
    with _one_turn(sid):
        row = _session(sid)
        state = row["state"]
        if state["done"]:
            raise HTTPException(409, "phiên đã kết luận")
        if not text.strip() and not data:
            raise HTTPException(400, "cần chữ hoặc ảnh")
        n0 = len(state["calls"])
        turn = S.answer(state, SCEN, text, image=data, graph_floor=_graph_floor(row["so_tk"]))
        db.add_message(sid, "user", (text + " [ảnh]" if data else text).strip())
        db.add_message(sid, "assistant", turn["text"])
        warn = _graph_warning(row["so_tk"], state, [m["text"] for m in db.messages(sid) if m["role"] == "user"])
        db.save_session(sid, row["so_tk"], row["so_tien"], state)
        _save_report(sid, row["so_tk"], row["so_tien"], state)
    return _with_graph_warning(_turn_out(sid, turn, state, n0), warn)


@app.post("/sessions/{sid}/stop", dependencies=[Depends(own_session)])
def stop(sid: str):
    """"Dừng, tôi muốn chuyển" (U2): the first press asks for one more answer; the next concludes from the chat
    model's latest guess (no chat call; an ordinary guess ends chưa đủ căn cứ)."""
    with _one_turn(sid):
        row = _session(sid)
        state = row["state"]
        if state["done"]:
            raise HTTPException(409, "phiên đã kết luận")
        n0 = len(state["calls"])
        turn = S.stop(state, SCEN, graph_floor=_graph_floor(row["so_tk"]))
        db.add_message(sid, "assistant", turn["text"])  # staff see the request too; the chat model never does
        warn = _graph_warning(row["so_tk"], state, [m["text"] for m in db.messages(sid) if m["role"] == "user"])
        db.save_session(sid, row["so_tk"], row["so_tien"], state)
        _save_report(sid, row["so_tk"], row["so_tien"], state)
    return _with_graph_warning(_turn_out(sid, turn, state, n0), warn)


def _save_report(sid: str, so_tk: str, so_tien, state: dict) -> int | None:
    """Once the session has its conclusion (U2): the staff report (no button yet), the label it brings, the account
    graph, and the Jev score in the background. Once per session: a second call returns the saved report's id."""
    if not state["done"]:
        return None
    rid = db.report_id(sid)
    if rid is not None:
        return rid
    c = state["conclusion"]
    content = {"bang_cau_chuyen": state["table"], "phan_phoi": c["phan_phoi"], "ket_luan": c,
               "cau_da_hoi": state["asked"], "hoi_thoai": db.messages(sid), "so_tien": so_tien}
    said = [m["text"] for m in content["hoi_thoai"] if m["role"] == "user"]
    phones, domains, backups = _session_clues(so_tk, state, said)  # phone, link and backup account clues
    rid = db.add_report(
        sid, so_tk, c["muc"], c["top"], None, phones, domains, content, c.get("dung_som", False), tk_phu=backups
    )
    if c["muc"] == "giong_chieu_lua":
        apply_report_label(db, so_tk)  # yellow for everyone from 2 different customers; 1: light yellow (U2)
    try:
        promote_related_accounts(db, seed_accounts=[so_tk, *backups])  # loads the graph again, may promote to yellow
    except Exception:
        logging.getLogger("uvicorn.error").warning("graph: the update after a saved report failed", exc_info=True)
    if jev.enabled():  # the staff queue's score, in the background: the customer already has the answer
        jev.submit(state, SCEN, lambda fields: db.set_jev(rid, **fields))
    return rid


class DecisionIn(BaseModel):
    nut: Literal["dung_lai", "kiem_tra_them", "van_chuyen"]


@app.post("/sessions/{sid}/decision", dependencies=[Depends(own_session)])
def decision(sid: str, body: DecisionIn):
    """The customer's button: recorded on the report saved at the conclusion (pressing again changes the choice).
    After a staff reset the session's report is gone and report_id is None (the reset returns reports to the seed; the
    button does not bring the report back)."""
    with _one_turn(sid):
        row = _session(sid)
        state = row["state"]
        if not state["done"]:
            raise HTTPException(409, "phiên chưa kết luận")
        if "dung_som" in state["conclusion"]:  # concluded under U2: its report was saved then
            rid = db.report_id(sid)
        else:  # concluded before U2: no report yet
            rid = _save_report(sid, row["so_tk"], row["so_tien"], state)
        db.set_choice(sid, body.nut)
    return {"report_id": rid, "nhan_tai_khoan": (db.account(row["so_tk"]) or {"nhan": "moi"})["nhan"]}


@app.get("/staff/clusters", dependencies=[Depends(auth.staff_user)])
def clusters():
    """The account graph for staff (M4): every graph-yellow account waiting for a decision, groups of reports that
    share rare phone numbers or links (hubs and public numbers cut), ordered by a red-only multi-hop score that only
    orders, and the reports that ended in 'chưa đủ căn cứ' (possible new tricks) except the look-alike floor's."""
    out = build_staff_clusters(db, SCEN)
    for a in out["cho_duyet_tu_do_thi"] + [a for c in out["cum"] for a in c["tai_khoan"]]:
        a["ho_so"] = W.profile(db, a["so_tk"])  # facts next to each account (U3b), shown only
    return out


QUEUE_GROUPS = ("giong_chieu_lua", "chua_du_can_cu", "giong_binh_thuong")
JEV_GROUP = {"lua_dao": "giong_chieu_lua", "binh_thuong": "giong_binh_thuong"}  # scenario group -> verdict


@app.get("/staff/queue", dependencies=[Depends(auth.staff_user)])
def queue():
    """Every report, in the order staff should read them: by the chat verdict (giống chiêu lừa, chưa đủ căn cứ,
    giống bình thường), inside each by the Jev score, highest first, then the reports without a score, oldest first.
    jev_khac: Jev's pick is a scenario of the other definite group than the verdict (None when there is no pick or
    the verdict is chưa đủ căn cứ, which no pick can match). san_do_thi: the account-graph floor lowered an ordinary
    guess to chưa đủ căn cứ (the queue sorts by the lowered verdict); san_kho_phan_biet: the look-alike floor did (the
    scam scenario's name); du_doan: the chat model's own last guess."""
    def key(r):
        return (QUEUE_GROUPS.index(r["muc"]), r["jev_diem"] is None, -(r["jev_diem"] or 0.0), r["tao_luc"])

    out = []
    scores_by_tk = {s["so_tk"]: s for s in db.graph_node_scores()}
    for r in sorted(db.reports(), key=key):
        pick = SCEN.get(r["jev_chon"]) if r["jev_chon"] else None
        khac = JEV_GROUP[pick.nhom] != r["muc"] if pick and r["muc"] in JEV_GROUP.values() else None
        c = r["noi_dung"].get("ket_luan") or {}
        similar = c.get("san_kho_phan_biet")
        ns = scores_by_tk.get(r["so_tk"]) or {}
        out.append({"id": r["id"], "so_tk": r["so_tk"], "muc": r["muc"], "nut": r["nut"], "tao_luc": r["tao_luc"],
                    "kich_ban": SCEN[r["kich_ban"]].ten if r["kich_ban"] in SCEN else r["kich_ban"],
                    "kich_ban_tu": "bang_cau_chuyen" if r["muc"] == "chua_du_can_cu" and not similar else "mo_hinh",
                    "jev_diem": r["jev_diem"], "jev_chon": pick.ten if pick else r["jev_chon"], "jev_p": r["jev_p"],
                    "jev_khac": khac, "dung_som": bool(r["dung_som"]), "san_do_thi": bool(c.get("san_do_thi")),
                    "san_kho_phan_biet": SCEN[similar].ten if similar in SCEN else similar,
                    "du_doan": c.get("du_doan"),
                    "diem_do_thi": round(float(ns.get("risk_score", 0.0)), 4) if ns else None,
                    "bang_chung_do_thi": list(ns.get("evidence") or []),
                    "dong_gop_mo_hinh": dict(ns.get("contributions") or {})})
    return out


IDLE_SECONDS = 600  # a session with a customer message, no conclusion and no message for this long is "bỏ dở"
clock = time.time  # tests inject their own


@app.get("/staff/abandoned", dependencies=[Depends(auth.staff_user)])
def abandoned():
    """Sessions the customer left (U2): at least one customer message, no conclusion, no activity for 10 minutes.
    Worked out when staff read the page; nothing is written and no label changes."""
    return [{"session_id": r["id"], "so_tk": r["so_tk"], "khach": r["khach"], "bat_dau": r["tao_luc"],
             "cuoi": r["cuoi"], "tin_khach": r["tin_khach"]} for r in db.abandoned(clock() - IDLE_SECONDS)]


@app.get("/staff/reports/{rid}", dependencies=[Depends(auth.staff_user)])
def report(rid: int):
    """One report for staff. bang_cau_chuyen_nhan: the story table (noi_dung.bang_cau_chuyen, kept as it is) with
    Vietnamese names for fields, values and sources (core.schema.labelled)."""
    r = next((x for x in db.reports() if x["id"] == rid), None)
    if not r:
        raise HTTPException(404, "không có báo cáo này")
    r["tai_khoan"] = db.account(r["so_tk"])
    r["ho_so"] = W.profile(db, r["so_tk"])
    r["ten_kich_ban"] = scen_names()
    r["bang_cau_chuyen_nhan"] = labelled(r["noi_dung"].get("bang_cau_chuyen") or {})
    ns = precomputed_account_risk(db, r["so_tk"]) or {}
    r["diem_do_thi"] = round(float(ns.get("risk_score", 0.0)), 4) if ns else None
    r["bang_chung_do_thi"] = list(ns.get("evidence") or [])
    r["dong_gop_mo_hinh"] = dict(ns.get("contributions") or {})
    r["mo_hinh_do_thi"] = ns.get("model_version")
    return r


class LabelIn(BaseModel):
    hanh_dong: Literal["duyet", "go"]


@app.post("/staff/accounts/{so_tk}/label", dependencies=[Depends(auth.staff_user)])
def set_label(so_tk: str, body: LabelIn):
    so_tk = _account_number(so_tk)
    db.delete_graph_alert(so_tk)  # staff decided: no longer a pending graph yellow
    promoted, recalled = [], []
    if body.hanh_dong == "duyet":
        db.set_label(so_tk, "da_xac_nhan", "nhan_vien")
        promoted = promote_related_accounts(db, seed_accounts=[so_tk])
    else:  # "không phải lừa đảo": back to an unlabelled receiver, never promoted by the graph again
        db.set_label(so_tk, "moi", "nhan_vien_go")
        recalled = reconcile_auto_yellow_accounts(db, seed_accounts=[so_tk])
    return {**db.account(so_tk), "do_thi_chuyen_vang": promoted, "do_thi_go_vang": recalled}


@app.get("/staff/skips", dependencies=[Depends(auth.staff_user)])
def staff_skips():
    """Transfers made without the check (U1), per account, newest first inside: first the accounts with a skip made
    while the account was red (the customer may be a victim), then by the number of skips."""
    per: dict[str, dict] = {}
    for s in db.skips():  # newest first
        a = per.get(s["so_tk"])
        if a is None:
            acc = db.account(s["so_tk"]) or {"chu_tk": None, "nhan": "moi"}
            a = per[s["so_tk"]] = {"so_tk": s["so_tk"], "chu_tk": acc["chu_tk"], "nhan": acc["nhan"], "so_luot": 0,
                                   "co_luot_do": False, "luot": [], "ho_so": W.profile(db, s["so_tk"])}
        a["so_luot"] += 1
        a["co_luot_do"] = a["co_luot_do"] or s["canh_bao"] == "do"
        a["luot"].append({k: s[k] for k in ("khach", "nhan", "canh_bao", "so_tien", "tao_luc")})
    return sorted(per.values(), key=lambda a: (not a["co_luot_do"], -a["so_luot"], -a["luot"][0]["tao_luc"]))


@app.post("/staff/reset", dependencies=[Depends(auth.staff_user)])
def staff_reset():
    """"Khôi phục dữ liệu mẫu" (U1): first a copy of the database into backups/ next to it (app/seed.py), then, in one
    transaction, labels, reports, graph alerts, skips, "do not remind" marks and transfers back to the seed, the demo
    world (U3b) loaded again. Report ids go on from where they were, so a late Jev score for a deleted report lands on
    no other report. Sessions and messages stay, so a chat open during the reset still finishes; the usage log is a
    file the reset does not touch."""
    return {"bao_cao_mau": seed(db, reset=True, keep_sessions=True)}


OCR_PROBE_SECONDS = 30  # /healthz reuses one OCR probe this long, so anonymous hits make at most one outbound call
_ocr_probe = {"url": None, "at": 0.0, "ok": None}
_ocr_probe_lock = threading.Lock()


def _ocr_ok(url: str) -> bool:
    with _ocr_probe_lock:
        if _ocr_probe["url"] == url and time.monotonic() - _ocr_probe["at"] < OCR_PROBE_SECONDS:
            return _ocr_probe["ok"]
        try:
            ok = httpx.get(url.rstrip("/") + "/health", timeout=2.0).status_code == 200
        except httpx.HTTPError:
            ok = False
        _ocr_probe.update(url=url, at=time.monotonic(), ok=ok)
        return ok


@app.get("/healthz")
def healthz(request: Request):
    """No login, no paid call: whether local: models are being skipped after a failure (and until when), and whether
    the OCR service answers GET /health (on: OCR_URL set; its address is not shown; one probe per OCR_PROBE_SECONDS).
    The model chains only for a staff login. deploy/watcher.py reads only the status code."""
    until = S.local_skipped_until()
    ocr = {"on": bool(ocr_check.url()), "ok": None}
    if ocr["on"]:
        ocr["ok"] = _ocr_ok(ocr_check.url())
    until = datetime.fromtimestamp(until).astimezone().isoformat(timespec="seconds") if until else None
    out = {"local": {"skipped": until is not None, "until": until}, "ocr": ocr}
    user = auth.user_of(request)
    if user and user["vai"] == "nhan_vien":
        out["models"] = {"chat": S._models("chat"), "reader": S._models("reader"), "writer": S._models("ket_luan")}
    return out


class LoginIn(BaseModel):
    ten: str = ""  # defaults: a missing field is a wrong login (401), never a 422 that would echo the body back
    mat_khau: str = ""


LOGIN_PAGE = "/web/login.html"


@app.post("/login")
def login(body: LoginIn, request: Request):
    user = auth.log_in(body.ten, body.mat_khau, _ip(request))
    out = JSONResponse({**user, "trang": "/web/staff.html" if user["vai"] == "nhan_vien" else "/web/index.html"})
    out.set_cookie(auth.COOKIE, auth.cookie_value(user["ten"]), max_age=auth.LIFETIME, httponly=True, samesite="lax",
                   secure=request.url.scheme == "https")  # https behind Caddy: uvicorn --proxy-headers
    return out


@app.get("/logout")
def logout():
    out = RedirectResponse(LOGIN_PAGE, 303)
    out.delete_cookie(auth.COOKIE)
    return out


@app.get("/me")
def me(user: dict = Depends(auth.current_user)):
    return user


def _page(request: Request, name: str, staff: bool = False):
    """A page of web/ for a logged-in user (staff pages: admin only); logged out: the login page."""
    user = auth.user_of(request)
    if user is None:
        return RedirectResponse(LOGIN_PAGE, 303)
    if staff and user["vai"] != "nhan_vien":
        return HTMLResponse(f'<p>{auth.STAFF_TEXT} <a href="/web/index.html">Về trang chuyển tiền</a></p>', 403)
    return FileResponse(WEB / name)


# Before the /web mount, which serves the rest of web/ (the login page, the style sheet, the staff pages' script) to
# anyone.
@app.get("/web/index.html")
def customer_page(request: Request):
    return _page(request, "index.html")


@app.get("/web/staff.html")
def staff_page(request: Request):
    return _page(request, "staff.html", staff=True)


@app.get("/web/staff-reports.html")
def staff_reports_page(request: Request):
    return _page(request, "staff-reports.html", staff=True)


@app.get("/web/staff-approvals.html")
def staff_approvals_page(request: Request):
    return _page(request, "staff-approvals.html", staff=True)


@app.get("/web/staff-groups.html")
def staff_groups_page(request: Request):
    return _page(request, "staff-groups.html", staff=True)


@app.get("/")
def index():
    return RedirectResponse("/web/index.html")


app.mount("/web", StaticFiles(directory=WEB), name="web")
