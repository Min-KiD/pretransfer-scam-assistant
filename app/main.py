"""FastAPI backend: the 7 endpoints of design doc section 8, plus the static web pages.

    uvicorn app.main:app   (or ./run_app.sh)
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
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
from e7.service import (
    GRAPH_WARNING,
    apply_report_label,
    build_staff_clusters,
    extract_clues_from_text,
    is_graph_yellow,
    light_yellow_reporters,
    promote_related_accounts,
    reconcile_auto_yellow_accounts,
    session_warning,
)

from . import auth
from .db import DB


@asynccontextmanager
async def lifespan(_app):
    """At start: no login settings, no start (an open staff page by accident); then the models each kind of call uses
    (names only, never a key), once, in uvicorn's log."""
    missing = auth.missing_settings()
    if missing:
        raise RuntimeError(f"{', '.join(missing)} not set (environment or .env): the app does not start without login")
    logging.getLogger("uvicorn.error").info(
        "models: chat %s; reader %s; writer %s", *(",".join(S._models(k)) for k in ("chat", "reader", "ket_luan")))
    yield


app = FastAPI(title="Trợ lý hỏi lại trước khi chuyển tiền", lifespan=lifespan)
SCEN, SCEN_ISSUES = load()
db = DB()
WEB = Path(__file__).resolve().parent.parent / "web"


def scen_names() -> dict:
    return {k: v.ten for k, v in SCEN.items()}


class TransferIn(BaseModel):
    so_tk: str
    so_tien: int


# Light yellow (U2, e7/service.py): a customer whose own session about this account ended giong_chieu_lua is warned
# again; the brief's other customers see nothing. light_yellow_view is the only place that decides it.
LIGHT_YELLOW_TEXT = "Lần trước bạn kiểm tra, giao dịch tới tài khoản này có dấu hiệu giống chiêu lừa."


def light_yellow_view(own: bool) -> dict:
    """What /transfer/check adds for a light-yellow account. own: this customer made one of its reports. Others:
    nothing (vang_nhat false, the label's own warning and chat). A neutral reminder for others would go here."""
    if own:
        return {"vang_nhat": True, "canh_bao": "vang", "tro_chuyen": "bat_luon", "loi_vang_nhat": LIGHT_YELLOW_TEXT}
    return {"vang_nhat": False}


@app.post("/transfer/check")
def transfer_check(body: TransferIn, user: dict = Depends(auth.current_user)):
    so_tk = normalise_account(body.so_tk)
    if not so_tk:
        raise HTTPException(400, "số tài khoản trống")
    acc = db.account(so_tk) or {"so_tk": so_tk, "ngan_hang": None, "chu_tk": None, "loai": None, "nhan": "moi"}
    graph = is_graph_yellow(acc)  # yellow from the account graph (M4): its own sentence, not "being reported"
    out = {"so_tk": so_tk, "ngan_hang": acc["ngan_hang"], "chu_tk": acc["chu_tk"], "loai": acc["loai"],
           "nhan": acc["nhan"], "canh_bao": WARNING[acc["nhan"]], "tro_chuyen": CHAT[acc["nhan"]],
           "loi_moi": "Lần đầu chuyển cho người này. Kiểm tra nhanh 30 giây?" if acc["nhan"] == "moi" else None,
           "do_thi": graph, "loi_do_thi": GRAPH_WARNING if graph else None, "vang_nhat": False}
    reporters = light_yellow_reporters(db, so_tk)
    if reporters:
        out |= light_yellow_view(f"khach:{user['ten']}" in reporters)
    return out


class SessionIn(BaseModel):
    so_tk: str
    so_tien: int
    tin_mo_dau: str | None = None
    # Whether the account holder's name matches who the other side says they are (the chat prompt's account line).
    # Absent: "chưa rõ có khớp", the condition E17 measured the app under. No UI sets it yet.
    ten_khop: Literal["co", "khong"] | None = None


def _turn_out(sid: str, turn: dict, state: dict) -> dict:
    out = {"session_id": sid, "text": turn["text"], "kind": turn["kind"], "done": state["done"],
           "so_cau_da_hoi": len(state["asked"]), "phan_phoi": turn.get("phan_phoi", {}), "ten_kich_ban": scen_names()}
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
    if "doc_anh" in turn:
        out["doc_anh"] = turn["doc_anh"]
    return out


def _session_clues(so_tk: str, state: dict, texts: list[str]) -> tuple[list[str], list[str]]:
    """Phone numbers and link domains the customer gave in this session: chat text and screenshot strings."""
    phones, domains = set(state["table"]["chuoi_trich"]["phone"]), set(state["table"]["chuoi_trich"]["link"])
    for t in texts:
        p, d = extract_clues_from_text(t, exclude_account=so_tk)
        phones.update(p)
        domains.update(d)
    return sorted(phones), sorted(domains)


def _with_graph_warning(out: dict, so_tk: str, state: dict, texts: list[str]) -> dict:
    """M4, this session only: the clues of this session shared with a staff-confirmed account. Nothing is written;
    the customer gets a boolean and one fixed sentence, never the clue, the other account or a score."""
    warn = session_warning(db, so_tk, *_session_clues(so_tk, state, texts))
    out["canh_bao_do_thi"] = warn
    out["loi_do_thi"] = GRAPH_WARNING if warn else None
    return out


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
    if not _may_start(_ip(request)):
        raise HTTPException(429, LIMIT_TEXT)
    so_tk = normalise_account(body.so_tk)
    acc = db.account(so_tk) or {"nhan": "moi", "loai": None}
    state = S.new_state(acc["nhan"], acc["loai"], body.ten_khop, body.so_tien)
    sid = uuid.uuid4().hex[:12]
    state["so_tk"], state["sid"] = so_tk, sid  # sid: the usage log's session id
    turn = S.start(state, SCEN, body.tin_mo_dau)
    if body.tin_mo_dau:  # rows are written once the turn has an answer, so a retried request leaves no duplicate
        db.add_message(sid, "user", body.tin_mo_dau)
    db.add_message(sid, "assistant", turn["text"])
    db.save_session(sid, so_tk, body.so_tien, state, khach=user["ten"])
    _save_report(sid, so_tk, body.so_tien, state)
    return _with_graph_warning(_turn_out(sid, turn, state), so_tk, state, [body.tin_mo_dau or ""])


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


@app.post("/sessions/{sid}/messages", dependencies=[Depends(own_session)])
def post_message(sid: str, text: str = Form(""), image: UploadFile | None = File(None)):
    """A plain def: FastAPI runs it in its thread pool, so a turn waiting on a model does not block other requests."""
    row = _session(sid)
    state = row["state"]
    if state["done"]:
        raise HTTPException(409, "phiên đã kết luận")
    data = image.file.read() if image is not None else None
    if not text.strip() and not data:
        raise HTTPException(400, "cần chữ hoặc ảnh")
    if data and len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, "ảnh quá 8 MB")
    turn = S.answer(state, SCEN, text, image=data)
    db.add_message(sid, "user", (text + " [ảnh]" if data else text).strip())
    db.add_message(sid, "assistant", turn["text"])
    db.save_session(sid, row["so_tk"], row["so_tien"], state)
    _save_report(sid, row["so_tk"], row["so_tien"], state)
    texts = [m["text"] for m in db.messages(sid) if m["role"] == "user"]
    return _with_graph_warning(_turn_out(sid, turn, state), row["so_tk"], state, texts)


@app.post("/sessions/{sid}/stop", dependencies=[Depends(own_session)])
def stop(sid: str):
    """"Dừng, tôi muốn chuyển" (U2): the first press asks for one more answer; the next concludes from the chat
    model's latest guess (no chat call; an ordinary guess ends chưa đủ căn cứ)."""
    row = _session(sid)
    state = row["state"]
    if state["done"]:
        raise HTTPException(409, "phiên đã kết luận")
    turn = S.stop(state, SCEN)
    db.add_message(sid, "assistant", turn["text"])  # staff see the request too; the chat model never does
    db.save_session(sid, row["so_tk"], row["so_tien"], state)
    _save_report(sid, row["so_tk"], row["so_tien"], state)
    texts = [m["text"] for m in db.messages(sid) if m["role"] == "user"]
    return _with_graph_warning(_turn_out(sid, turn, state), row["so_tk"], state, texts)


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
    phones, domains = _session_clues(so_tk, state, said)  # the report carries typed clues too (M4)
    rid = db.add_report(sid, so_tk, c["muc"], c["top"], None, phones, domains, content, c.get("dung_som", False))
    if c["muc"] == "giong_chieu_lua":
        apply_report_label(db, so_tk)  # yellow for everyone from 2 different customers; 1: light yellow (U2)
    promote_related_accounts(db)  # M4: graph yellows need saved reports of 2 customers (e7/service.py)
    if jev.enabled():  # the staff queue's score, in the background: the customer already has the answer
        jev.submit(state, SCEN, lambda fields: db.set_jev(rid, **fields))
    return rid


class DecisionIn(BaseModel):
    nut: Literal["dung_lai", "kiem_tra_them", "van_chuyen"]


@app.post("/sessions/{sid}/decision", dependencies=[Depends(own_session)])
def decision(sid: str, body: DecisionIn):
    """The customer's button: recorded on the report saved at the conclusion (pressing again changes the choice)."""
    row = _session(sid)
    state = row["state"]
    if not state["done"]:
        raise HTTPException(409, "phiên chưa kết luận")
    rid = _save_report(sid, row["so_tk"], row["so_tien"], state)  # a session concluded before U2 has none yet
    db.set_choice(sid, body.nut)
    return {"report_id": rid, "nhan_tai_khoan": (db.account(row["so_tk"]) or {"nhan": "moi"})["nhan"]}


@app.get("/staff/clusters", dependencies=[Depends(auth.staff_user)])
def clusters():
    """The account graph for staff (M4): every graph-yellow account waiting for a decision, groups of reports that
    share rare phone numbers or links (hubs and public numbers cut), ordered by a red-only multi-hop score that only
    orders, and the reports that ended in 'chưa đủ căn cứ' (possible new tricks)."""
    return build_staff_clusters(db, SCEN)


QUEUE_GROUPS = ("giong_chieu_lua", "chua_du_can_cu", "giong_binh_thuong")
JEV_GROUP = {"lua_dao": "giong_chieu_lua", "binh_thuong": "giong_binh_thuong"}  # scenario group -> verdict


@app.get("/staff/queue", dependencies=[Depends(auth.staff_user)])
def queue():
    """Every report, in the order staff should read them: by the chat verdict (giống chiêu lừa, chưa đủ căn cứ,
    giống bình thường), inside each by the Jev score, highest first, then the reports without a score, oldest first.
    jev_khac: Jev's pick is a scenario of the other definite group than the verdict (None when there is no pick or
    the verdict is chưa đủ căn cứ, which no pick can match)."""
    def key(r):
        return (QUEUE_GROUPS.index(r["muc"]), r["jev_diem"] is None, -(r["jev_diem"] or 0.0), r["tao_luc"])

    out = []
    for r in sorted(db.reports(), key=key):
        pick = SCEN.get(r["jev_chon"]) if r["jev_chon"] else None
        khac = JEV_GROUP[pick.nhom] != r["muc"] if pick and r["muc"] in JEV_GROUP.values() else None
        out.append({"id": r["id"], "so_tk": r["so_tk"], "muc": r["muc"], "nut": r["nut"], "tao_luc": r["tao_luc"],
                    "kich_ban": SCEN[r["kich_ban"]].ten if r["kich_ban"] in SCEN else r["kich_ban"],
                    "jev_diem": r["jev_diem"], "jev_chon": pick.ten if pick else r["jev_chon"], "jev_p": r["jev_p"],
                    "jev_khac": khac, "dung_som": bool(r["dung_som"])})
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
    r = next((x for x in db.reports() if x["id"] == rid), None)
    if not r:
        raise HTTPException(404, "không có báo cáo này")
    r["tai_khoan"] = db.account(r["so_tk"])
    r["ten_kich_ban"] = scen_names()
    return r


class LabelIn(BaseModel):
    hanh_dong: Literal["duyet", "go"]


@app.post("/staff/accounts/{so_tk}/label", dependencies=[Depends(auth.staff_user)])
def set_label(so_tk: str, body: LabelIn):
    so_tk = normalise_account(so_tk)
    db.delete_graph_alert(so_tk)  # staff decided: no longer a pending graph yellow
    promoted, recalled = [], []
    if body.hanh_dong == "duyet":
        db.set_label(so_tk, "da_xac_nhan", "nhan_vien")
        promoted = promote_related_accounts(db)
    else:  # "không phải lừa đảo": back to an unlabelled receiver, never promoted by the graph again
        db.set_label(so_tk, "moi", "nhan_vien_go")
        recalled = reconcile_auto_yellow_accounts(db)
    return {**db.account(so_tk), "do_thi_chuyen_vang": promoted, "do_thi_go_vang": recalled}


@app.get("/healthz")
def healthz():
    """No paid call: the model chains, whether local: models are being skipped after a failure (and until when), and
    whether the OCR service answers GET /health (on: OCR_URL set; its address is not shown)."""
    until = S.local_skipped_until()
    ocr = {"on": bool(ocr_check.url()), "ok": None}
    if ocr["on"]:
        try:
            ocr["ok"] = httpx.get(ocr_check.url().rstrip("/") + "/health", timeout=2.0).status_code == 200
        except httpx.HTTPError:
            ocr["ok"] = False
    until = datetime.fromtimestamp(until).astimezone().isoformat(timespec="seconds") if until else None
    return {"models": {"chat": S._models("chat"), "reader": S._models("reader"), "writer": S._models("ket_luan")},
            "local": {"skipped": until is not None, "until": until}, "ocr": ocr}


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


# Before the /web mount, which serves the rest of web/ (the login page, the style sheet) to anyone.
@app.get("/web/index.html")
def customer_page(request: Request):
    return _page(request, "index.html")


@app.get("/web/staff.html")
def staff_page(request: Request):
    return _page(request, "staff.html", staff=True)


@app.get("/")
def index():
    return RedirectResponse("/web/index.html")


app.mount("/web", StaticFiles(directory=WEB), name="web")
